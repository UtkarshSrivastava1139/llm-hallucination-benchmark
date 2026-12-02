(function () {
  const experiments = document.getElementById("comparison-experiments");
  const dataset = document.getElementById("comparison-dataset");
  const variant = document.getElementById("comparison-variant");
  const modelSearch = document.getElementById("comparison-model-search");
  const models = document.getElementById("comparison-models");
  const selectAll = document.getElementById("select-all-models");
  const selectAllRuns = document.getElementById("select-all-runs");
  const compareButton = document.getElementById("load-comparison");
  const status = document.getElementById("comparison-status");
  const table = document.getElementById("comparison-table");
  const questionSelect = document.getElementById("comparison-question");
  const responsePanel = document.getElementById("comparison-responses");
  let comparison = null;

  function setStatus(message, failed = false) {
    status.textContent = message;
    status.classList.toggle("field-error", failed);
  }

  function renderEmptyChart(id, title, description) {
    document.getElementById(id).innerHTML = `
      <div class="empty-state"><div class="empty-state-inner">
        <h3>${LLMTrust.escapeHtml(title)}</h3><p>${LLMTrust.escapeHtml(description)}</p>
      </div></div>`;
  }

  function clearComparison(message) {
    comparison = null;
    table.innerHTML = `<div class="empty-state"><div class="empty-state-inner"><h3>${LLMTrust.escapeHtml(message)}</h3></div></div>`;
    responsePanel.innerHTML = `<div class="empty-state"><div class="empty-state-inner"><h3>Response comparison unavailable</h3><p>Select two or more models with common question results.</p></div></div>`;
    questionSelect.innerHTML = `<option value="">No questions available</option>`;
    [
      ["accuracy-chart", "Accuracy"],
      ["reference-mismatch-chart", "Reference-mismatch proxy"],
      ["consistency-chart", "Consistency"],
      ["sensitivity-chart", "Prompt answer-change rate"],
      ["latency-chart", "Latency"],
      ["token-chart", "Token usage"]
    ].forEach(([id, title]) =>
      renderEmptyChart(id, `${title} unavailable`, "Select models and compare their stored results.")
    );
  }

  function fillOptions(select, values, placeholder) {
    const current = select.value;
    select.innerHTML = `<option value="">${LLMTrust.escapeHtml(placeholder)}</option>` + values.map(value =>
      `<option value="${LLMTrust.escapeHtml(value)}">${LLMTrust.escapeHtml(value)}</option>`
    ).join("");
    if (values.includes(current)) select.value = current;
  }

  async function loadExperiments() {
    const data = await LLMTrust.get("/api/experiments?limit=100");
    const available = (data.experiments || []).filter(item => item.response_count > 0);
    experiments.innerHTML = available.map(item =>
      `<option value="${LLMTrust.escapeHtml(item.experiment_id)}">${LLMTrust.escapeHtml(item.name || item.experiment_id)}</option>`
    ).join("");
    Array.from(experiments.options).forEach(option => { option.selected = true; });
    await loadOptions();
  }

  async function loadOptions() {
    comparison = null;
    const selectedRuns = Array.from(experiments.selectedOptions, option => option.value);
    if (!selectedRuns.length) {
      models.innerHTML = "";
      fillOptions(dataset, [], "Choose common dataset");
      fillOptions(variant, [], "Choose prompt variant");
      clearComparison("Select one or more experiment runs");
      return;
    }

    const params = new URLSearchParams();
    selectedRuns.forEach(runId => params.append("experiment_ids", runId));
    const data = await LLMTrust.get(`/api/analytics/comparison?${params}`);
    const selectedDataset = dataset.value;
    const selectedVariant = variant.value;
    fillOptions(dataset, data.datasets || [], "Choose common dataset");
    fillOptions(variant, data.prompt_variants || [], "Choose prompt variant");
    if (selectedDataset && (data.datasets || []).includes(selectedDataset)) {
      dataset.value = selectedDataset;
    } else if (data.datasets && data.datasets.length) {
      dataset.value = data.datasets[0];
    }
    if (selectedVariant && (data.prompt_variants || []).includes(selectedVariant)) {
      variant.value = selectedVariant;
    } else if (data.prompt_variants && data.prompt_variants.length) {
      variant.value = data.prompt_variants.includes("direct")
        ? "direct"
        : data.prompt_variants[0];
    }

    const filteredParams = new URLSearchParams();
    selectedRuns.forEach(runId => filteredParams.append("experiment_ids", runId));
    if (dataset.value) filteredParams.set("dataset", dataset.value);
    if (variant.value) filteredParams.set("prompt_variant", variant.value);
    const filtered = await LLMTrust.get(`/api/analytics/comparison?${filteredParams}`);
    const previous = new Set(Array.from(models.selectedOptions, option => option.value));
    models.innerHTML = (filtered.model_options || []).map(item => `
      <option value="${LLMTrust.escapeHtml(encodeURIComponent(JSON.stringify([item.experiment_id, item.provider, item.model_id])))}"
        data-experiment="${LLMTrust.escapeHtml(item.experiment_id)}"
        data-provider="${LLMTrust.escapeHtml(item.provider)}"
        data-model="${LLMTrust.escapeHtml(item.model_id)}">
        ${LLMTrust.escapeHtml(item.label)} (${item.question_count} questions)
      </option>`).join("");
    Array.from(models.options).forEach(option => {
      option.selected = previous.has(option.value);
    });
    filterModels();
    clearComparison(
      filtered.model_options.length < 2
        ? "Fewer than two model runs have results for the selected filters."
        : "Select at least two models to compare."
    );
    setStatus(
      filtered.model_options.length < 2
        ? "Select compatible experiment runs or choose another dataset / prompt variant."
        : `${filtered.model_options.length} model runs available across ${selectedRuns.length} experiment runs.`
    );
  }

  function filterModels() {
    const needle = modelSearch.value.trim().toLowerCase();
    Array.from(models.options).forEach(option => {
      option.hidden = Boolean(needle) && !option.textContent.toLowerCase().includes(needle);
    });
  }

  function metricValue(model, key) {
    const metrics = model.metrics;
    if (key === "accuracy") return metrics.accuracy;
    if (key === "reference_mismatch_rate") return metrics.reference_mismatch_rate;
    if (key === "consistency") return {
      value: metrics.consistency.value,
      denominator: metrics.consistency.groups
    };
    if (key === "answer_change_rate") return {
      value: metrics.prompt_sensitivity.answer_change_rate,
      denominator: metrics.prompt_sensitivity.groups
    };
    if (key === "latency") return {
      value: metrics.latency.mean,
      denominator: metrics.latency.count,
      unit: " s"
    };
    if (key === "token_usage") return {
      value: metrics.token_usage.average_total,
      denominator: metrics.token_usage.count,
      unit: " tokens"
    };
    if (key === "abstention_rate") return metrics.abstention_rate;
    return { value: null, denominator: 0 };
  }

  function formatMetric(metric, percentage = true) {
    if (!metric || metric.value == null) return "—";
    const value = percentage
      ? LLMTrust.formatPercent(metric.value)
      : `${LLMTrust.formatNumber(metric.value, 2)}${metric.unit || ""}`;
    return metric.denominator == null
      ? value
      : `${value} (n=${LLMTrust.formatNumber(metric.denominator)})`;
  }

  function renderTable(modelsData) {
    const definitions = [
      ["Accuracy", "accuracy", true],
      ["Reference-mismatch proxy", "reference_mismatch_rate", true],
      ["Consistency", "consistency", true],
      ["Answer change rate", "answer_change_rate", true],
      ["Correctness flip rate", "correctness_flip_rate", true],
      ["Prompt error rate", "prompt_error_rate", true],
      ["Abstention rate", "abstention_rate", true],
      ["Mean latency", "latency", false],
      ["Average total tokens", "token_usage", false]
    ];
    table.innerHTML = `<div class="table-wrap"><table class="data-table"><thead><tr><th>Metric</th>${modelsData.map(item => `<th>${LLMTrust.escapeHtml(item.label)}</th>`).join("")}</tr></thead><tbody>${definitions.map(([label, key, percentage]) => `
      <tr><th>${label}</th>${modelsData.map(item => {
        let value;
        if (key === "correctness_flip_rate" || key === "prompt_error_rate") {
          const field = key === "correctness_flip_rate" ? "correctness_flip_rate" : "prompt_error_rate";
          value = { value: item.metrics.prompt_sensitivity[field], denominator: item.metrics.prompt_sensitivity.groups };
        } else {
          value = metricValue(item, key);
        }
        return `<td>${formatMetric(value, percentage)}</td>`;
      }).join("")}</tr>`).join("")}</tbody></table></div>
      <p class="field-help">Accuracy and hallucination denominators use only stored labels. Errors, empty responses, and unclassified answers are shown in coverage below.</p>
      <div class="table-wrap"><table class="data-table"><thead><tr><th>Model run</th><th>Available questions</th><th>Common questions compared</th><th>Responses in comparison</th><th>Answers</th><th>Errors</th><th>Empty</th><th>Unclassified</th></tr></thead><tbody>${modelsData.map(item => `
      <tr><td>${LLMTrust.escapeHtml(item.label)}</td><td>${item.coverage.available_questions}</td><td>${item.coverage.common_questions}</td><td>${item.metrics.response_count}</td><td>${item.metrics.answered_count}</td><td>${item.metrics.error_count}</td><td>${item.metrics.empty_response_count}</td><td>${item.metrics.unclassified_count}</td></tr>`).join("")}</tbody></table></div>`;
  }

  function renderChart(id, modelsData, key, title, percentage = true) {
    const values = modelsData.map(item => metricValue(item, key));
    if (!values.some(item => item && item.value != null)) {
      renderEmptyChart(id, `${title} unavailable`, "No eligible stored values are available for this metric.");
      return;
    }
    if (!window.Plotly) {
      renderEmptyChart(id, "Chart library unavailable", "The comparison table contains the stored metric values.");
      return;
    }
    Plotly.newPlot(id, [{
      x: modelsData.map(item => item.label),
      y: values.map(item => item && item.value),
      type: "bar",
      marker: { color: "#1f5eff" },
      text: values.map(item => item && item.value != null
        ? (percentage ? `${item.value}%` : `${item.value}${item.unit || ""}`)
        : "Unavailable"),
      hovertemplate: "%{x}<br>%{text}<extra></extra>"
    }], {
      margin: { t: 20, r: 16, b: 90, l: 54 },
      yaxis: percentage ? { title: title, range: [0, 100] } : { title: title },
      plot_bgcolor: "#fff",
      paper_bgcolor: "#fff"
    }, { responsive: true, displayModeBar: false });
  }

  function renderQuestion() {
    if (!comparison) return;
    const question = comparison.questions.find(item => item.question_id === questionSelect.value);
    if (!question) {
      responsePanel.innerHTML = `<div class="empty-state"><div class="empty-state-inner"><h3>No shared questions</h3><p>The selected models have no common successful question results for these filters.</p></div></div>`;
      return;
    }
    responsePanel.innerHTML = `
      <p class="text-muted">${LLMTrust.escapeHtml(question.dataset)} · ${LLMTrust.escapeHtml(question.question_id)}</p>
      <h3>Question</h3><div class="answer-block">${LLMTrust.escapeHtml(question.question || "Question text unavailable")}</div>
      <h3>Reference answer</h3><div class="answer-block">${LLMTrust.escapeHtml(question.reference_answer || "Reference answer unavailable")}</div>
      <div class="grid-2" style="margin-top:16px">${question.responses.map(response => `
        <article class="panel">
          <div class="panel-header"><h3 class="panel-title">${LLMTrust.escapeHtml(response.experiment_name)} · ${LLMTrust.escapeHtml(response.model_provider)}/${LLMTrust.escapeHtml(response.model_id)}</h3></div>
          <div class="panel-body">
            <div class="detail-grid">
              <div class="detail-item"><span class="detail-label">Correctness</span><strong>${LLMTrust.escapeHtml(response.correctness || "Unclassified")}</strong></div>
              <div class="detail-item"><span class="detail-label">Reference classification</span><strong>${LLMTrust.escapeHtml(response.reference_classification || "Unclassified")}</strong></div>
              <div class="detail-item"><span class="detail-label">Latency</span><strong>${response.latency_seconds == null ? "—" : `${LLMTrust.formatNumber(response.latency_seconds, 3)} s`}</strong></div>
              <div class="detail-item"><span class="detail-label">Input / output tokens</span><strong>${LLMTrust.escapeHtml(response.token_usage.input_tokens ?? "—")} / ${LLMTrust.escapeHtml(response.token_usage.output_tokens ?? "—")}</strong></div>
            </div>
            <h4>Response</h4><div class="answer-block">${LLMTrust.escapeHtml(response.model_response || "No response")}</div>
          </div>
        </article>`).join("")}</div>`;
  }

  function renderComparison(data) {
    comparison = data;
    if (data.models.length < 2) {
      clearComparison("Select at least two models");
      setStatus("Select at least two models to compare.", true);
      return;
    }
    renderTable(data.models);
    renderChart("accuracy-chart", data.models, "accuracy", "Accuracy (%)");
    renderChart("reference-mismatch-chart", data.models, "reference_mismatch_rate", "Reference-mismatch proxy (%)");
    renderChart("consistency-chart", data.models, "consistency", "Consistency (%)");
    renderChart("sensitivity-chart", data.models, "answer_change_rate", "Answer change rate (%)");
    renderChart("latency-chart", data.models, "latency", "Mean latency (seconds)", false);
    renderChart("token-chart", data.models, "token_usage", "Average total tokens", false);
    const previousQuestion = questionSelect.value;
    questionSelect.innerHTML = (data.questions || []).map(item =>
      `<option value="${LLMTrust.escapeHtml(item.question_id)}">${LLMTrust.escapeHtml(item.question_id)} · ${LLMTrust.escapeHtml((item.question || "").slice(0, 100))}</option>`
    ).join("");
    if (data.questions.some(item => item.question_id === previousQuestion)) {
      questionSelect.value = previousQuestion;
    }
    if (!data.questions.length) {
      questionSelect.innerHTML = `<option value="">No shared questions</option>`;
    }
    renderQuestion();
    const compatible = data.questions.length;
    setStatus(`${data.models.length} models compared; ${compatible} common questions. Stored labels are descriptive, not independently validated.`);
  }

  async function loadComparison() {
    const selected = Array.from(models.selectedOptions).map(option => ({
      experimentId: option.dataset.experiment,
      provider: option.dataset.provider,
      model: option.dataset.model
    }));
    if (selected.length < 2) {
      clearComparison("Select at least two models");
      setStatus("Select at least two models to compare.", true);
      return;
    }
    if (selected.length > 4) {
      setStatus("Select no more than four models.", true);
      return;
    }

    const params = new URLSearchParams();
    Array.from(experiments.selectedOptions).forEach(option => {
      params.append("experiment_ids", option.value);
    });
    if (dataset.value) params.set("dataset", dataset.value);
    if (variant.value) params.set("prompt_variant", variant.value);
    selected.forEach(item => {
      params.append("model_experiment", item.experimentId);
      params.append("provider", item.provider);
      params.append("model", item.model);
    });
    compareButton.disabled = true;
    setStatus("Loading stored model results...");
    try {
      const data = await LLMTrust.get(`/api/analytics/comparison?${params}`);
      renderComparison(data);
    } catch (error) {
      clearComparison("Unable to load comparison");
      setStatus(error.message, true);
    } finally {
      compareButton.disabled = false;
    }
  }

  experiments.addEventListener("change", () => loadOptions().catch(error => setStatus(error.message, true)));
  dataset.addEventListener("change", () => loadOptions().catch(error => setStatus(error.message, true)));
  variant.addEventListener("change", () => loadOptions().catch(error => setStatus(error.message, true)));
  modelSearch.addEventListener("input", filterModels);
  selectAll.addEventListener("click", () => {
    const available = Array.from(models.options).filter(option => !option.hidden);
    Array.from(models.options).forEach(option => { option.selected = false; });
    available.slice(0, 4).forEach(option => { option.selected = true; });
    if (available.length > 4) {
      setStatus("The comparison workspace supports up to four models; selected the first four visible options.");
    }
  });
  selectAllRuns.addEventListener("click", () => {
    Array.from(experiments.options).forEach(option => { option.selected = true; });
    loadOptions().catch(error => setStatus(error.message, true));
  });
  compareButton.addEventListener("click", loadComparison);
  questionSelect.addEventListener("change", renderQuestion);
  loadExperiments().catch(error => {
    clearComparison("Unable to load experiment choices");
    setStatus(error.message, true);
  });
})();
