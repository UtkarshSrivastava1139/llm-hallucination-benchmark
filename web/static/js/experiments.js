(async function () {
  const list = document.getElementById("experiment-list");
  const search = document.getElementById("experiment-search");
  const status = document.getElementById("experiment-status");
  const showAllModels = document.getElementById("experiment-show-all-models");
  const progressPanel = document.getElementById("experiment-progress-panel");
  const progressList = document.getElementById("experiment-progress-list");
  let modelCatalog = [];
  let modelEligibility = new Map();
  let modelRowIndex = 1;
  const pollingExperiments = new Set();
  const progressById = new Map();

  async function loadModelRegistry() {
    const [providerData, catalogData, eligibilityData] = await Promise.all([
      LLMTrust.get("/api/models/providers"),
      LLMTrust.get("/api/models/catalog"),
      LLMTrust.get("/api/models/eligibility")
    ]);
    modelCatalog = catalogData.models || [];
    modelEligibility = new Map(
      (eligibilityData.eligibility || []).map(item => [`${item.provider}/${item.model_id}`, item])
    );
    const providerNames = (providerData.providers || []).map(item => item.name);
    modelContainer.querySelectorAll('[name="provider"]').forEach(select => {
      const current = select.value;
      if (providerNames.length) {
        select.innerHTML = providerNames.map(name =>
          `<option value="${LLMTrust.escapeHtml(name)}">${LLMTrust.escapeHtml(name)}</option>`
        ).join("");
        select.value = providerNames.includes(current) ? current : providerNames[0];
      }
    });
    modelContainer.querySelectorAll(".experiment-model-row").forEach(populateModelDatalist);
  }

  const VERIFIED_WORKING_MODELS = new Set([
    "gemini/gemini-3.5-flash-lite",
    "gemini/models/gemini-3.5-flash-lite",
    "groq/qwen/qwen3.8-27b",
    "groq/openai/gpt-oss-120b",
    "groq/openai/gpt-oss-20b",
    "nvidia/nvidia/nemotron-3-ultra-550b-a55b",
    "openrouter/nvidia/nemotron-3-ultra-550b-a55b:free",
    "openrouter/google/gemma-4-31b-it:free",
    "openrouter/google/gemma-4-26b-a4b-it:free"
  ]);

  function modelPriority(item) {
    const key = `${item.provider}/${item.model_id}`;
    const elig = modelEligibility.get(key);
    const isFree = LLMTrust.isFreeModel(item, modelEligibility);
    const accessPassed = elig && ["passed", "working", "verified"].includes(String(elig.access_test || "").toLowerCase());
    if (isFree && (accessPassed || VERIFIED_WORKING_MODELS.has(key))) return 0;
    if (isFree) return 1;
    return 2;
  }

  function populateModelDatalist(row) {
    const provider = row.querySelector('[name="provider"]').value;
    const datalist = row.querySelector("datalist");
    if (!datalist) return;
    const items = modelCatalog
      .filter(item => item.provider === provider && (showAllModels.checked || LLMTrust.isFreeModel(item, modelEligibility)))
      .slice()
      .sort((a, b) => {
        const diff = modelPriority(a) - modelPriority(b);
        if (diff !== 0) return diff;
        return String(a.model_id || "").localeCompare(String(b.model_id || ""));
      });
    datalist.innerHTML = items.map(item => {
      const tier = modelPriority(item);
      const baseName = item.display_name || item.model_id;
      const badge = tier === 0 ? "★ Free & Working" : tier === 1 ? "Free" : "Paid / Unverified";
      return `<option value="${LLMTrust.escapeHtml(item.model_id)}" label="${LLMTrust.escapeHtml(`${baseName} (${badge})`)}"></option>`;
    }).join("");
  }

  async function loadDatasetChoices() {
    const data = await LLMTrust.get("/api/datasets");
    const datasetSelect = document.getElementById("experiment-dataset");
    const selected = datasetSelect.value;
    const names = Object.keys(data.datasets || {});
    datasetSelect.innerHTML = `<option value="">All datasets</option>` + names.map(name =>
      `<option value="${LLMTrust.escapeHtml(name)}">${LLMTrust.escapeHtml(name)}</option>`
    ).join("");
    if (names.includes(selected)) datasetSelect.value = selected;
  }

  function renderProgress(progress) {
    const experimentId = progress.experiment_id;
    const previous = progressById.get(experimentId) || {};
    const responseCount = Number(progress.responses) || 0;
    const previousResponseCount = Number(previous.responses) || 0;
    const newRun = progress.status === "running"
      && previous.status
      && previous.status !== "running";
    const current = {
      ...previous,
      ...progress,
      planned_responses: progress.planned_responses ?? previous.planned_responses,
      runStartedAt: newRun ? Date.now() : previous.runStartedAt || Date.now(),
      lastResponseAt: newRun
        ? (responseCount > 0 ? Date.now() : null)
        : responseCount > previousResponseCount
        ? Date.now()
        : previous.lastResponseAt || (responseCount > 0 ? Date.now() : null)
    };
    progressById.set(experimentId, current);
    progressPanel.hidden = false;
    progressList.innerHTML = Array.from(progressById.values()).map(item => {
      const responses = Number.isFinite(Number(item.responses)) ? Number(item.responses) : 0;
      const planned = Number(item.planned_responses);
      const hasPlan = item.planned_responses != null && Number.isFinite(planned) && planned > 0;
      const percent = hasPlan ? Math.min(100, Math.floor(responses / planned * 100)) : null;
      const label = item.name || item.experiment_id;
      const statusLabel = item.stopping
        ? "Stopping"
        : item.status === "starting"
        ? "Submitting"
        : item.status === "completed"
        ? "Completed"
        : item.status === "completed_with_errors"
        ? "Completed with errors"
        : item.status === "stopped"
        ? "Stopped"
        : item.status === "failed"
          ? "Failed"
          : item.active && responses === 0
            ? "Starting"
            : item.active
              ? "Running"
              : "Worker not confirmed";
      const progressBar = hasPlan
        ? `<progress max="100" value="${percent}" aria-label="Experiment progress" style="width:100%"></progress>`
        : `<progress max="100" aria-label="Experiment progress" style="width:100%"></progress>`;
      const count = item.status === "starting"
        ? "The run is being submitted; response tracking starts once it is accepted."
        : hasPlan
          ? `${responses} of ${planned} responses saved (${percent}%)`
          : `${responses} responses saved`;
      const evaluationCount = Number.isFinite(Number(item.evaluations))
        ? Number(item.evaluations)
        : 0;
      const inactiveMessage = item.status === "running" && !item.active
        ? `<p class="field-help">The database reports this run is in progress; this server has not confirmed its worker yet. Saved-response counts will continue to refresh.</p>`
        : "";
      const lastActivityAt = item.lastResponseAt || item.runStartedAt;
      const idleSeconds = lastActivityAt == null
        ? 0
        : Math.floor((Date.now() - lastActivityAt) / 1000);
      const idleMessage = item.status === "running" && idleSeconds >= 30
        ? `<p class="field-help">No new response has been saved for ${formatElapsed(idleSeconds)}. A provider request may still be retrying; check worker/server availability if this continues.</p>`
        : "";
      const stopButton = item.status === "running" && item.experiment_id && !String(item.experiment_id).startsWith("submission-")
        ? `<button class="button button-danger stop-experiment" type="button" data-id="${LLMTrust.escapeHtml(item.experiment_id)}" ${item.stopping ? "disabled" : ""}><i data-lucide="square"></i> ${item.stopping ? "Stopping..." : "Stop"}</button>`
        : "";
      return `<article class="detail-item" aria-busy="${item.status === "running" || item.status === "starting"}" style="margin-bottom:10px">
        <div class="toolbar"><strong>${LLMTrust.escapeHtml(label)}</strong><span class="badge ${item.status === "completed" ? "badge-success" : item.status === "failed" ? "badge-danger" : "badge-warning"}">${statusLabel}</span>${stopButton}</div>
        ${progressBar}
        ${item.status === "starting" ? "" : `<div class="detail-grid">
          <div class="detail-item"><span class="detail-label">Responses saved</span><strong>${count}</strong></div>
          <div class="detail-item"><span class="detail-label">Evaluations saved</span><strong>${LLMTrust.formatNumber(evaluationCount)}</strong></div>
        </div>`}
        ${item.status === "starting" ? `<p class="field-help">${count}</p>` : ""}
        ${inactiveMessage}
        ${idleMessage}
        ${item.error ? `<p class="field-error" role="alert">${LLMTrust.escapeHtml(item.error)}</p>` : ""}
        ${item.status === "starting" ? "" : `<a href="/experiments?experiment=${encodeURIComponent(item.experiment_id)}">View detailed analysis</a>`}
      </article>`;
    }).join("");
  }

  function formatElapsed(seconds) {
    if (seconds < 60) return `${seconds} seconds`;
    const minutes = Math.floor(seconds / 60);
    const remainingSeconds = seconds % 60;
    return remainingSeconds ? `${minutes}m ${remainingSeconds}s` : `${minutes} minutes`;
  }

  function renderAnalysisChart(containerId, modelRuns, series, options = {}) {
    const container = document.getElementById(containerId);
    const values = series.map(item =>
      modelRuns.map(modelRun => item.value(modelRun.metrics))
    );
    if (!values.some(row => row.some(value => value != null && Number.isFinite(Number(value))))) {
      container.innerHTML = `<div class="empty-state"><div class="empty-state-inner"><h3>${LLMTrust.escapeHtml(options.unavailableTitle || "Metric unavailable")}</h3><p>${LLMTrust.escapeHtml(options.unavailableMessage || "No eligible stored values are available.")}</p></div></div>`;
      return;
    }
    if (!window.Plotly) {
      container.innerHTML = `<p class="field-help">Charts are unavailable because the chart library did not load. The analysis table still contains the stored values.</p>`;
      return;
    }
    window.Plotly.react(
      container,
      series.map((item, index) => ({
        x: modelRuns.map(modelRun => modelRun.label),
        y: values[index],
        name: item.label,
        type: "bar",
        hovertemplate: "%{x}<br>%{fullData.name}: %{y}<extra></extra>"
      })),
      {
        barmode: "group",
        margin: { t: 18, r: 12, b: 96, l: 56 },
        yaxis: options.percentage ? { title: options.yTitle, range: [0, 100] } : { title: options.yTitle },
        plot_bgcolor: "#fff",
        paper_bgcolor: "#fff",
        legend: { orientation: "h", y: 1.12 }
      },
      { responsive: true, displayModeBar: false }
    );
  }

  function renderAnalysisTable(modelRuns) {
    const metricCell = (metric, numerator = null, unit = "%") => {
      if (!metric || metric.value == null) return "—";
      const value = unit === "%"
        ? LLMTrust.formatPercent(metric.value)
        : `${LLMTrust.formatNumber(metric.value, 3)}${unit}`;
      const denominator = metric.denominator == null
        ? ""
        : ` <span class="text-muted">(n=${LLMTrust.formatNumber(metric.denominator)})</span>`;
      const counts = numerator == null || metric.denominator == null
        ? ""
        : ` <span class="text-muted">(${LLMTrust.formatNumber(numerator)}/${LLMTrust.formatNumber(metric.denominator)})</span>`;
      return `${value}${counts || denominator}`;
    };
    const numberCell = (value, digits = 2) =>
      value == null ? "—" : LLMTrust.formatNumber(value, digits);
    const unitCell = (value, unit, digits = 3) =>
      value == null ? "—" : `${LLMTrust.formatNumber(value, digits)} ${unit}`;

    return `<div class="table-wrap"><table class="data-table"><thead><tr>
      <th>Model</th><th>Responses</th><th>Answered</th><th>Errors</th><th>Empty</th><th>Unclassified</th>
      <th>All-question accuracy</th><th>Attempted accuracy</th><th>Accuracy coverage</th><th>Hallucination rate (reference-mismatch proxy)</th>
      <th>Mismatch coverage</th><th>Abstention rate</th><th>Consistency</th>
      <th>Answer change</th><th>Correctness flips</th><th>Prompt errors</th>
      <th>Mean latency</th><th>Median latency</th><th>P90 latency</th>
      <th>Avg input tokens</th><th>Avg output tokens</th><th>Avg total tokens</th>
      <th>Total input tokens</th><th>Total output tokens</th><th>Total tokens</th>
    </tr></thead><tbody>${modelRuns.map(item => {
      const metrics = item.metrics;
      return `<tr>
        <th>${LLMTrust.escapeHtml(item.label)}</th>
        <td>${LLMTrust.formatNumber(metrics.response_count)}</td>
        <td>${LLMTrust.formatNumber(metrics.answered_count)}</td>
        <td>${LLMTrust.formatNumber(metrics.error_count)}</td>
        <td>${LLMTrust.formatNumber(metrics.empty_response_count)}</td>
        <td>${LLMTrust.formatNumber(metrics.unclassified_count)}</td>
        <td>${metricCell(metrics.accuracy, metrics.accuracy.correct)}</td>
        <td>${metricCell(metrics.attempted_accuracy, metrics.attempted_accuracy.correct)}</td>
        <td>${LLMTrust.formatPercent(metrics.accuracy.coverage_percent)}</td>
        <td>${metricCell(metrics.reference_mismatch_rate, metrics.reference_mismatch_rate.reference_mismatches)}</td>
        <td>${LLMTrust.formatPercent(metrics.reference_mismatch_rate.coverage_percent)}</td>
        <td>${metricCell(metrics.abstention_rate, metrics.abstention_rate.abstentions)}</td>
        <td>${metricCell({ value: metrics.consistency.value, denominator: metrics.consistency.groups })}</td>
        <td>${metricCell({ value: metrics.prompt_sensitivity.answer_change_rate, denominator: metrics.prompt_sensitivity.groups })}</td>
        <td>${metricCell({ value: metrics.prompt_sensitivity.correctness_flip_rate, denominator: metrics.prompt_sensitivity.groups })}</td>
        <td>${metricCell({ value: metrics.prompt_sensitivity.prompt_error_rate, denominator: metrics.prompt_sensitivity.groups })}</td>
        <td>${unitCell(metrics.latency.mean, "s")}</td>
        <td>${unitCell(metrics.latency.median, "s")}</td>
        <td>${unitCell(metrics.latency.p90, "s")}</td>
        <td>${numberCell(metrics.token_usage.average_input)}</td>
        <td>${numberCell(metrics.token_usage.average_output)}</td>
        <td>${numberCell(metrics.token_usage.average_total)}</td>
        <td>${numberCell(metrics.token_usage.input_total, 0)}</td>
        <td>${numberCell(metrics.token_usage.output_total, 0)}</td>
        <td>${numberCell(metrics.token_usage.total, 0)}</td>
      </tr>`;
    }).join("")}</tbody></table></div>`;
  }

  function renderKeyResults(modelRuns) {
    return `<section aria-labelledby="experiment-key-results-title">
      <h3 id="experiment-key-results-title">Key result metrics</h3>
      <div class="grid-2">${modelRuns.map(item => {
        const metrics = item.metrics;
        const mismatch = metrics.reference_mismatch_rate;
        const mismatchDetail = mismatch.denominator
          ? `${LLMTrust.formatNumber(mismatch.reference_mismatches)}/${LLMTrust.formatNumber(mismatch.denominator)} classified factual responses`
          : "No eligible classified factual responses";
        const consistencyDetail = metrics.consistency.groups
          ? `${LLMTrust.formatNumber(metrics.consistency.groups)} repeated-response groups`
          : "Requires at least two repetitions";
        const sensitivity = metrics.prompt_sensitivity;
        const sensitivityDetail = sensitivity.groups
          ? `Correctness flips: ${LLMTrust.formatPercent(sensitivity.correctness_flip_rate)} · ${LLMTrust.formatNumber(sensitivity.groups)} question groups`
          : "Requires at least two prompt variants";
        return `<article class="panel">
          <div class="panel-header"><h4 class="panel-title">${LLMTrust.escapeHtml(item.label)}</h4></div>
          <div class="panel-body"><div class="kpi-grid">
            <div class="kpi"><span class="kpi-label">Hallucination rate (proxy)</span><strong class="kpi-value">${LLMTrust.formatPercent(mismatch.value)}</strong><span class="kpi-detail">${mismatchDetail}</span></div>
            <div class="kpi"><span class="kpi-label">All-question accuracy</span><strong class="kpi-value">${LLMTrust.formatPercent(metrics.accuracy.value)}</strong><span class="kpi-detail">${LLMTrust.formatNumber(metrics.accuracy.correct)}/${LLMTrust.formatNumber(metrics.accuracy.denominator)} planned responses</span></div>
            <div class="kpi"><span class="kpi-label">Consistency</span><strong class="kpi-value">${LLMTrust.formatPercent(metrics.consistency.value)}</strong><span class="kpi-detail">${consistencyDetail}</span></div>
            <div class="kpi"><span class="kpi-label">Prompt sensitivity (answer changes)</span><strong class="kpi-value">${LLMTrust.formatPercent(sensitivity.answer_change_rate)}</strong><span class="kpi-detail">${sensitivityDetail}</span></div>
          </div></div>
        </article>`;
      }).join("")}</div>
      <p class="field-help">Hallucination rate is shown as a reference-mismatch proxy, not claim-level verification. Prompt sensitivity is unavailable unless multiple prompt variants were run.</p>
    </section>`;
  }

  function renderAnalysisContent(analytics) {
    const content = document.getElementById("experiment-analysis-content");
    const modelRuns = analytics.models || [];
    if (window.Plotly) {
      [
        "experiment-quality-chart",
        "experiment-outcomes-chart",
        "experiment-latency-chart",
        "experiment-token-chart",
        "experiment-robustness-chart",
        "experiment-variant-chart"
      ].forEach(id => {
        const chart = document.getElementById(id);
        if (chart) window.Plotly.purge(chart);
      });
    }
    if (!modelRuns.length) {
      content.innerHTML = `<div class="empty-state"><div class="empty-state-inner"><h3>No model responses yet</h3><p>Progress appears above. Refresh this analysis after responses have been saved.</p></div></div>`;
      return;
    }

    content.innerHTML = `
      ${renderKeyResults(modelRuns)}
      <p class="field-help">Accuracy uses all planned responses; the hallucination-rate proxy uses eligible classified factual responses.</p>
      ${renderAnalysisTable(modelRuns)}
      <div class="grid-2" style="margin-top:16px">
        <section class="panel"><div class="panel-header"><h4 class="panel-title">Accuracy and hallucination-rate proxy</h4></div><div id="experiment-quality-chart" class="chart chart-small" role="img" aria-label="Accuracy and hallucination-rate proxy by model"></div></section>
        <section class="panel"><div class="panel-header"><h4 class="panel-title">Response outcomes</h4></div><div id="experiment-outcomes-chart" class="chart chart-small" role="img" aria-label="Answered, error, and empty response counts by model"></div></section>
        <section class="panel"><div class="panel-header"><h4 class="panel-title">Latency</h4></div><div id="experiment-latency-chart" class="chart chart-small" role="img" aria-label="Mean and median latency by model"></div></section>
        <section class="panel"><div class="panel-header"><h4 class="panel-title">Average token usage</h4></div><div id="experiment-token-chart" class="chart chart-small" role="img" aria-label="Average input, output, and total tokens by model"></div></section>
        <section class="panel"><div class="panel-header"><h4 class="panel-title">Consistency and prompt sensitivity</h4></div><div id="experiment-robustness-chart" class="chart chart-small" role="img" aria-label="Consistency and prompt sensitivity metrics by model"></div></section>
        <section class="panel"><div class="panel-header"><h4 class="panel-title">Accuracy by prompt variant</h4></div><div id="experiment-variant-chart" class="chart chart-small" role="img" aria-label="Accuracy by model and prompt variant"></div></section>
      </div>`;

    renderAnalysisChart("experiment-quality-chart", modelRuns, [
      { label: "All-question accuracy (%)", value: metrics => metrics.accuracy.value },
      { label: "Hallucination rate (reference-mismatch proxy) (%)", value: metrics => metrics.reference_mismatch_rate.value }
    ], { percentage: true, yTitle: "Rate (%)" });
    renderAnalysisChart("experiment-outcomes-chart", modelRuns, [
      { label: "Answered", value: metrics => metrics.answered_count },
      { label: "Errors", value: metrics => metrics.error_count },
      { label: "Empty", value: metrics => metrics.empty_response_count }
    ], { yTitle: "Responses" });
    renderAnalysisChart("experiment-latency-chart", modelRuns, [
      { label: "Mean (s)", value: metrics => metrics.latency.mean },
      { label: "Median (s)", value: metrics => metrics.latency.median },
      { label: "P90 (s)", value: metrics => metrics.latency.p90 }
    ], { yTitle: "Seconds" });
    renderAnalysisChart("experiment-token-chart", modelRuns, [
      { label: "Input tokens", value: metrics => metrics.token_usage.average_input },
      { label: "Output tokens", value: metrics => metrics.token_usage.average_output },
      { label: "Total tokens", value: metrics => metrics.token_usage.average_total }
    ], { yTitle: "Average tokens" });
    renderAnalysisChart("experiment-robustness-chart", modelRuns, [
      { label: "Consistency (%)", value: metrics => metrics.consistency.value },
      { label: "Answer change (%)", value: metrics => metrics.prompt_sensitivity.answer_change_rate },
      { label: "Correctness flips (%)", value: metrics => metrics.prompt_sensitivity.correctness_flip_rate },
      { label: "Prompt errors (%)", value: metrics => metrics.prompt_sensitivity.prompt_error_rate }
    ], { percentage: true, yTitle: "Rate (%)" });
    const variants = Array.from(new Set(modelRuns.flatMap(item =>
      (item.metrics.prompt_sensitivity.by_variant || []).map(result => result.prompt_variant)
    )));
    renderAnalysisChart("experiment-variant-chart", modelRuns, variants.map(promptVariant => ({
      label: promptVariant,
      value: metrics => {
        const result = (metrics.prompt_sensitivity.by_variant || [])
          .find(item => item.prompt_variant === promptVariant);
        return result ? result.accuracy : null;
      }
    })), { percentage: true, yTitle: "Accuracy (%)" });
  }

  function renderExperimentDetail(detail, experimentId) {
    const experiment = detail.experiment;
    const configuration = experiment.configuration || {};
    const detailBody = document.getElementById("experiment-detail-body");
    detailBody.innerHTML = `
      <div class="detail-grid">
        <div class="detail-item"><span class="detail-label">Status</span><strong>${LLMTrust.escapeHtml(experiment.status)}</strong></div>
        <div class="detail-item"><span class="detail-label">Responses saved</span><strong>${LLMTrust.formatNumber(detail.responses.length)}</strong></div>
        <div class="detail-item"><span class="detail-label">Evaluation records</span><strong>${LLMTrust.formatNumber(detail.evaluations.length)}</strong></div>
        <div class="detail-item"><span class="detail-label">Dataset</span><strong>${LLMTrust.escapeHtml((configuration.datasets || []).join(", ") || "All datasets")}</strong></div>
        <div class="detail-item"><span class="detail-label">Created</span><strong>${LLMTrust.escapeHtml(experiment.created_at || "--")}</strong></div>
        <div class="detail-item"><span class="detail-label">Completed</span><strong>${LLMTrust.escapeHtml(experiment.completed_at || "--")}</strong></div>
      </div>
      <div class="panel-body" style="padding-left:0;padding-right:0">
        <div class="toolbar"><h3>Detailed experiment analysis</h3><button class="button" id="refresh-experiment-analysis" type="button">Refresh analysis</button></div>
        <div class="toolbar">
          <label class="field">Dataset
            <select class="select" id="experiment-analysis-dataset"><option value="">All datasets</option></select>
          </label>
          <label class="field">Prompt variant
            <select class="select" id="experiment-analysis-variant"><option value="">All variants</option></select>
          </label>
        </div>
        <div id="experiment-analysis-content"><div class="loading">Loading analysis</div></div>
      </div>
      <div class="toolbar">
        <a class="button" href="/responses?experiment=${encodeURIComponent(experimentId)}">Inspect responses</a>
        <a class="button" href="/api/reports/${encodeURIComponent(experimentId)}/json">Export JSON</a>
      </div>
      <details class="panel-body" style="padding-left:0;padding-right:0">
        <summary>Experiment configuration</summary>
        <pre class="answer-block">${LLMTrust.escapeHtml(JSON.stringify(configuration, null, 2))}</pre>
      </details>`;

    document.getElementById("experiment-analysis-dataset")
      .addEventListener("change", () => loadDetailedAnalytics(experimentId));
    document.getElementById("experiment-analysis-variant")
      .addEventListener("change", () => loadDetailedAnalytics(experimentId));
    document.getElementById("refresh-experiment-analysis")
      .addEventListener("click", () => loadDetailedAnalytics(experimentId));
  }

  async function loadDetailedAnalytics(experimentId) {
    const content = document.getElementById("experiment-analysis-content");
    const datasetSelect = document.getElementById("experiment-analysis-dataset");
    const variantSelect = document.getElementById("experiment-analysis-variant");
    const params = new URLSearchParams({ experiment_id: experimentId });
    if (datasetSelect.value) params.set("dataset", datasetSelect.value);
    if (variantSelect.value) params.set("prompt_variant", variantSelect.value);
    LLMTrust.setLoading(content, "Loading stored experiment analysis");
    try {
      const analytics = await LLMTrust.get(`/api/analytics/comparison?${params}`);
      const datasetValue = datasetSelect.value;
      const variantValue = variantSelect.value;
      datasetSelect.innerHTML = `<option value="">All datasets</option>` + (analytics.datasets || []).map(value =>
        `<option value="${LLMTrust.escapeHtml(value)}">${LLMTrust.escapeHtml(value)}</option>`
      ).join("");
      variantSelect.innerHTML = `<option value="">All variants</option>` + (analytics.prompt_variants || []).map(value =>
        `<option value="${LLMTrust.escapeHtml(value)}">${LLMTrust.escapeHtml(value)}</option>`
      ).join("");
      if ((analytics.datasets || []).includes(datasetValue)) datasetSelect.value = datasetValue;
      if ((analytics.prompt_variants || []).includes(variantValue)) variantSelect.value = variantValue;
      renderAnalysisContent(analytics);
    } catch (failure) {
      LLMTrust.renderError(content, failure);
    }
  }

  async function pollExperiment(experimentId, initialProgress = null) {
    if (pollingExperiments.has(experimentId)) return;
    pollingExperiments.add(experimentId);
    if (initialProgress) renderProgress(initialProgress);
    try {
      await new Promise(resolve => setTimeout(resolve, 500));
      for (let attempt = 0; attempt < 600; attempt += 1) {
        const progress = await LLMTrust.get(`/api/experiments/${encodeURIComponent(experimentId)}/progress`);
        renderProgress(progress);
        if (["completed", "completed_with_errors", "stopped", "failed"].includes(progress.status)) {
          await load();
          return;
        }
        await new Promise(resolve => setTimeout(resolve, 2000));
      }
      const progress = progressById.get(experimentId);
      if (progress) {
        renderProgress({
          ...progress,
          error: "Progress polling stopped after 20 minutes. Refresh to check the experiment status."
        });
      }
    } catch (error) {
      const progress = progressById.get(experimentId);
      if (progress) renderProgress({ ...progress, error: error.message });
      else LLMTrust.renderError(progressList, error);
    } finally {
      pollingExperiments.delete(experimentId);
    }
  }

  async function load() {
    LLMTrust.setLoading(list, "Loading experiments");
    try {
      const params = new URLSearchParams();
      if (status.value) params.set("status", status.value);
      if (search.value.trim()) params.set("search", search.value.trim());
      const data = await LLMTrust.get(`/api/experiments?${params}`);
      if (!data.experiments.length) {
        list.innerHTML = `<div class="empty-state"><div class="empty-state-inner"><i data-lucide="flask-conical"></i><h3>No experiments found</h3><p>Adjust the filters or create a new benchmark run.</p></div></div>`;
      } else {
        list.innerHTML = `<div class="table-wrap"><table class="data-table"><thead><tr><th>Name</th><th>Status</th><th>Models</th><th>Responses</th><th>Created</th><th>Actions</th></tr></thead><tbody>${data.experiments.map(item => `
          <tr><td><a href="/experiments?experiment=${encodeURIComponent(item.experiment_id)}">${LLMTrust.escapeHtml(item.name || item.experiment_id)}</a></td>
          <td><span class="badge ${item.status === "completed" ? "badge-success" : item.status === "failed" ? "badge-danger" : "badge-warning"}">${LLMTrust.escapeHtml(item.status)}</span></td>
          <td>${LLMTrust.escapeHtml((item.models || []).map(model => model.model_id).join(", ") || "Not recorded")}</td>
          <td class="numeric">${item.response_count}</td><td>${LLMTrust.escapeHtml(item.created_at || "")}</td>
          <td><div class="toolbar"><a class="button" href="/experiments?experiment=${encodeURIComponent(item.experiment_id)}">View analysis</a>${item.status === "running" ? `<button class="button button-danger stop-experiment" type="button" data-id="${LLMTrust.escapeHtml(item.experiment_id)}"><i data-lucide="square"></i> Stop</button>` : ""}<button class="button resume-experiment" type="button" data-id="${LLMTrust.escapeHtml(item.experiment_id)}" ${item.status === "running" ? "disabled" : ""}><i data-lucide="rotate-cw"></i> Resume</button></div></td></tr>`).join("")}</tbody></table></div>`;
      }
      data.experiments
        .filter(item => item.status === "running")
        .forEach(item => pollExperiment(item.experiment_id));
    } catch (error) {
      LLMTrust.renderError(list, error);
    }
    if (window.lucide) window.lucide.createIcons();

    const detailId = new URLSearchParams(window.location.search).get("experiment");
    if (detailId) {
      const detailPanel = document.getElementById("experiment-detail");
      const detailBody = document.getElementById("experiment-detail-body");
      detailPanel.style.display = "block";
      try {
        const detail = await LLMTrust.get(`/api/experiments/${encodeURIComponent(detailId)}`);
        renderExperimentDetail(detail, detailId);
        await loadDetailedAnalytics(detailId);
      } catch (error) {
        LLMTrust.renderError(detailBody, error);
      }
    }
  }

  search.addEventListener("input", debounce(load, 300));
  status.addEventListener("change", load);
  async function handleStopClick(button) {
    button.disabled = true;
    try {
      const response = await fetch(`/api/experiments/${encodeURIComponent(button.dataset.id)}/stop`, { method: "POST" });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || "Unable to stop experiment.");
      const existing = progressById.get(button.dataset.id);
      if (existing) {
        renderProgress({
          ...existing,
          status: result.status === "stopped" ? "stopped" : existing.status,
          stopping: result.status === "stopping"
        });
      }
      await load();
    } catch (failure) {
      LLMTrust.renderError(list, failure);
    } finally {
      button.disabled = false;
    }
  }

  progressList.addEventListener("click", async event => {
    const stopButton = event.target.closest(".stop-experiment");
    if (stopButton) await handleStopClick(stopButton);
  });

  list.addEventListener("click", async event => {
    const stopButton = event.target.closest(".stop-experiment");
    if (stopButton) {
      await handleStopClick(stopButton);
      return;
    }
    const button = event.target.closest(".resume-experiment");
    if (!button) return;
    button.disabled = true;
    try {
      const response = await fetch(`/api/experiments/${encodeURIComponent(button.dataset.id)}/resume`, { method: "POST" });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || "Unable to resume experiment.");
      await load();
      pollExperiment(button.dataset.id);
    } catch (failure) {
      LLMTrust.renderError(list, failure);
    } finally {
      button.disabled = false;
    }
  });
  const modal = document.getElementById("create-experiment-modal");
  const openModal = document.getElementById("open-create-experiment");
  const closeModal = document.getElementById("close-create-experiment");
  const cancelModal = document.getElementById("cancel-create-experiment");
  const form = document.getElementById("create-experiment-form");
  const error = document.getElementById("create-experiment-error");
  const modelContainer = document.getElementById("experiment-models");
  const addModelButton = document.getElementById("add-experiment-model");

  function applySavedDefaults() {
    const savedTemperature = Number(localStorage.getItem("llmtrust.defaultTemperature"));
    const savedRepetitions = Number(localStorage.getItem("llmtrust.defaultRepetitions"));
    if (Number.isFinite(savedTemperature) && savedTemperature >= 0 && savedTemperature <= 2) {
      form.elements.temperature.value = String(savedTemperature);
    }
    if (Number.isInteger(savedRepetitions) && savedRepetitions >= 1 && savedRepetitions <= 10) {
      form.elements.repetitions.value = String(savedRepetitions);
    }
  }

  applySavedDefaults();

  addModelButton.addEventListener("click", () => {
    if (modelContainer.querySelectorAll(".experiment-model-row").length >= 4) {
      error.textContent = "At most four models can be compared.";
      return;
    }
    const row = document.createElement("div");
    row.className = "toolbar experiment-model-row";
    const datalistId = `experiment-model-catalog-${modelRowIndex++}`;
    row.innerHTML = `
      <select class="select" name="provider" aria-label="Provider"></select>
      <input class="input" name="model" list="${datalistId}" placeholder="Search or enter model ID" aria-label="Model identifier" required>
      <datalist id="${datalistId}"></datalist>
      <button class="button" type="button" aria-label="Remove model"><i data-lucide="trash-2"></i></button>`;
    row.querySelector("button").addEventListener("click", () => row.remove());
    row.querySelector('[name="provider"]').addEventListener("change", () => populateModelDatalist(row));
    modelContainer.appendChild(row);
    loadModelRegistry().catch(failure => { error.textContent = failure.message; });
    if (window.lucide) window.lucide.createIcons();
  });

  openModal.addEventListener("click", () => {
    modal.classList.add("open");
  });
  [closeModal, cancelModal].forEach(button => button.addEventListener("click", () => modal.classList.remove("open")));

  form.addEventListener("submit", async event => {
    event.preventDefault();
    error.textContent = "";
    const formData = new FormData(form);
    const dataset = formData.get("dataset");
    const sampleSize = formData.get("sample_size");
    const models = Array.from(modelContainer.querySelectorAll(".experiment-model-row")).map(row => ({
      provider: row.querySelector('[name="provider"]').value,
      model: row.querySelector('[name="model"]').value.trim()
    })).filter(item => item.model);
    if (!models.length) {
      error.textContent = "Enter at least one model identifier.";
      return;
    }
    const promptVariants = formData.getAll("prompt_variants");
    if (!promptVariants.length) {
      error.textContent = "Select at least one prompt variant.";
      return;
    }
    const payload = {
      name: formData.get("name"),
      models,
      datasets: dataset ? [dataset] : [],
      sample_size: sampleSize ? Number(sampleSize) : null,
      seed: Number(formData.get("seed") || 42),
      category: null,
      split: formData.get("split") || null,
      temperature: Number(formData.get("temperature") || 0),
      max_tokens: Number(formData.get("max_tokens") || 512),
      repetitions: Number(formData.get("repetitions")),
      prompt_variant: promptVariants[0],
      prompt_variants: promptVariants,
      system_instruction: formData.get("system_instruction") || null,
      provider_params: {},
      timeout_seconds: 60,
      max_retries: 2,
      use_cache: true,
      allow_paid: false,
      max_concurrency: 4,
      per_provider_concurrency: 2
    };
    const submit = document.getElementById("submit-create-experiment");
    submit.disabled = true;
    submit.textContent = "Starting";
    progressPanel.hidden = false;
    const submissionId = `submission-${Date.now()}`;
    const submissionProgress = {
      experiment_id: submissionId,
      name: payload.name,
      status: "starting",
      active: true,
      responses: 0,
      evaluations: 0
    };
    progressById.set(submissionId, submissionProgress);
    renderProgress(submissionProgress);
    modal.classList.remove("open");
    progressPanel.scrollIntoView({ behavior: "smooth", block: "start" });
    try {
      const response = await fetch("/api/experiments", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload)
      });
      if (!response.ok) {
        const failure = await response.json();
        throw new Error(failure.detail || "Unable to start the experiment.");
      }
      const accepted = await response.json();
      progressById.delete(submissionId);
      modal.classList.remove("open");
      form.reset();
      applySavedDefaults();
      load();
      pollExperiment(accepted.experiment_id, {
        experiment_id: accepted.experiment_id,
        name: payload.name,
        status: accepted.status,
        active: true,
        responses: 0,
        planned_responses: accepted.planned_responses
      });
    } catch (failure) {
      error.textContent = failure.message;
      modal.classList.add("open");
      progressById.delete(submissionId);
      if (progressById.size) {
        renderProgress(Array.from(progressById.values())[0]);
      } else {
        progressPanel.hidden = true;
      }
    } finally {
      submit.disabled = false;
      submit.textContent = "Start experiment";
    }
  });
  function debounce(fn, wait) {
    let timer;
    return function () { clearTimeout(timer); timer = setTimeout(fn, wait); };
  }
  modelContainer.querySelectorAll('[name="provider"]').forEach(select => {
    select.addEventListener("change", () => populateModelDatalist(select.closest(".experiment-model-row")));
  });
  showAllModels.addEventListener("change", () => {
    modelContainer.querySelectorAll(".experiment-model-row").forEach(populateModelDatalist);
  });
  loadModelRegistry().catch(failure => { error.textContent = failure.message; });
  loadDatasetChoices().catch(failure => { error.textContent = failure.message; });
  load();
})();
