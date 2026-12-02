(async function () {
  const experimentSelect = document.getElementById("response-experiment");
  const search = document.getElementById("response-search");
  const list = document.getElementById("response-list");
  const provider = document.getElementById("response-provider");
  const model = document.getElementById("response-model");
  const status = document.getElementById("response-status");
  const variant = document.getElementById("response-variant");
  const correctness = document.getElementById("response-correctness");
  const hallucination = document.getElementById("response-hallucination");
  let currentPage = 1;

  async function loadExperiments() {
    const data = await LLMTrust.get("/api/experiments?limit=100");
    experimentSelect.innerHTML = `<option value="">Select experiment</option>` + data.experiments.map(item =>
      `<option value="${LLMTrust.escapeHtml(item.experiment_id)}">${LLMTrust.escapeHtml(item.name || item.experiment_id)}</option>`
    ).join("");
    const preset = new URLSearchParams(window.location.search).get("experiment");
    if (preset && data.experiments.some(item => item.experiment_id === preset)) {
      experimentSelect.value = preset;
      await loadResponses();
    }
  }

  async function loadResponses() {
    const experimentId = experimentSelect.value;
    if (!experimentId) return;
    LLMTrust.setLoading(list, "Loading responses");
    try {
      const params = new URLSearchParams({ experiment_id: experimentId, page: String(currentPage), page_size: "25" });
      if (search.value.trim()) params.set("search", search.value.trim());
      if (provider.value) params.set("provider", provider.value);
      if (model.value) params.set("model", model.value);
      if (status.value) params.set("request_status", status.value);
      if (variant.value) params.set("prompt_variant", variant.value);
      if (correctness.value) params.set("correctness", correctness.value);
      if (hallucination.value) params.set("hallucination", hallucination.value);
      const data = await LLMTrust.get(`/api/responses?${params}`);
      fillSelect(provider, data.filters.providers, "All providers");
      fillSelect(model, data.filters.models, "All models");
      fillSelect(status, data.filters.request_statuses, "All statuses");
      fillSelect(variant, data.filters.prompt_variants, "All variants");
      if (!data.items.length) {
        list.innerHTML = `<div class="empty-state"><div class="empty-state-inner"><i data-lucide="search-x"></i><h3>No responses found</h3><p>Adjust the search or select another experiment.</p></div></div>`;
      } else {
        list.innerHTML = `<div class="table-wrap"><table class="data-table"><thead><tr><th>Question</th><th>Model</th><th>Variant</th><th>Correctness</th><th>Reference classification</th><th>Response</th><th>Latency</th></tr></thead><tbody>${data.items.map(row => `
          <tr><td title="${LLMTrust.escapeHtml(row.question || row.question_id)}">${LLMTrust.escapeHtml(row.question_id)}</td><td>${LLMTrust.escapeHtml(row.model_id)}</td><td>${LLMTrust.escapeHtml(row.prompt_variant)}</td>
          <td>${LLMTrust.escapeHtml(row.evaluation && row.evaluation.correctness || "Unclassified")}</td>          <td>${LLMTrust.escapeHtml(row.evaluation && row.evaluation.reference_classification || "Unclassified")}</td>
          <td><button class="button response-detail" type="button" data-id="${LLMTrust.escapeHtml(row.response_id)}"><span class="truncate">${LLMTrust.escapeHtml(row.model_response || "No response")}</span></button></td><td class="numeric">${row.latency_seconds == null ? "--" : `${Number(row.latency_seconds).toFixed(3)} s`}</td></tr>`).join("")}</tbody></table></div>
          <div class="pagination"><span>${data.total} responses</span><div class="toolbar"><button class="button" id="responses-prev" type="button" ${data.page <= 1 ? "disabled" : ""}>Previous</button><span>Page ${data.page}</span><button class="button" id="responses-next" type="button" ${data.page * data.page_size >= data.total ? "disabled" : ""}>Next</button></div></div>`;
      }
    } catch (error) {
      LLMTrust.renderError(list, error);
    }
    if (window.lucide) window.lucide.createIcons();
  }

  let timer;
  search.addEventListener("input", () => { clearTimeout(timer); currentPage = 1; timer = setTimeout(loadResponses, 300); });
  experimentSelect.addEventListener("change", () => { currentPage = 1; loadResponses(); });
  [provider, model, status, variant, correctness, hallucination].forEach(select => {
    select.addEventListener("change", () => { currentPage = 1; loadResponses(); });
  });
  list.addEventListener("click", async event => {
    const detailButton = event.target.closest(".response-detail");
    if (detailButton) {
      await openResponseDetail(detailButton.dataset.id);
    }
    if (event.target.closest("#responses-prev")) {
      currentPage = Math.max(1, currentPage - 1);
      loadResponses();
    }
    if (event.target.closest("#responses-next")) {
      currentPage += 1;
      loadResponses();
    }
  });

  function fillSelect(select, values, allLabel) {
    const current = select.value;
    select.innerHTML = `<option value="">${LLMTrust.escapeHtml(allLabel)}</option>` + values.map(value =>
      `<option value="${LLMTrust.escapeHtml(value)}">${LLMTrust.escapeHtml(value)}</option>`
    ).join("");
    if (values.includes(current)) select.value = current;
  }

  async function openResponseDetail(responseId) {
    const modal = document.getElementById("response-detail-modal");
    const body = document.getElementById("response-detail-body");
    modal.classList.add("open");
    body.innerHTML = `<div class="loading">Loading response</div>`;
    try {
      const detail = await LLMTrust.get(`/api/responses/${encodeURIComponent(experimentSelect.value)}/${encodeURIComponent(responseId)}`);
      const response = detail.response;
      const evaluation = detail.evaluation || {};
      const tokenUsage = response.token_usage || {};
      body.innerHTML = `
        <div class="detail-grid">
          <div class="detail-item"><span class="detail-label">Experiment</span><strong>${LLMTrust.escapeHtml(response.experiment_id)}</strong></div>
          <div class="detail-item"><span class="detail-label">Dataset</span><strong>${LLMTrust.escapeHtml(detail.dataset || "--")}</strong></div>
          <div class="detail-item"><span class="detail-label">Question ID</span><strong>${LLMTrust.escapeHtml(response.question_id)}</strong></div>
          <div class="detail-item"><span class="detail-label">Provider</span><strong>${LLMTrust.escapeHtml(response.provider)}</strong></div>
          <div class="detail-item"><span class="detail-label">Model</span><strong>${LLMTrust.escapeHtml(response.model_id)}</strong></div>
          <div class="detail-item"><span class="detail-label">Prompt variant</span><strong>${LLMTrust.escapeHtml(response.prompt_variant)}</strong></div>
          <div class="detail-item"><span class="detail-label">Status</span><strong>${LLMTrust.escapeHtml(response.request_status)}</strong></div>
          <div class="detail-item"><span class="detail-label">Latency</span><strong>${response.latency_seconds == null ? "--" : `${Number(response.latency_seconds).toFixed(3)} s`}</strong></div>
          <div class="detail-item"><span class="detail-label">Finish reason</span><strong>${LLMTrust.escapeHtml(response.finish_reason || "--")}</strong></div>
          <div class="detail-item"><span class="detail-label">Input / output tokens</span><strong>${LLMTrust.escapeHtml(tokenUsage.input_tokens ?? "--")} / ${LLMTrust.escapeHtml(tokenUsage.output_tokens ?? "--")}</strong></div>
          <div class="detail-item"><span class="detail-label">Correctness</span><strong>${LLMTrust.escapeHtml(evaluation.correctness || "Unclassified")}</strong></div>
          <div class="detail-item"><span class="detail-label">Reference classification</span><strong>${LLMTrust.escapeHtml(evaluation.reference_classification || "Unclassified")}</strong></div>
        </div>
        <h3>Question</h3><div class="answer-block">${LLMTrust.escapeHtml(detail.question || "Question text unavailable")}</div>
        <h3>Reference answer</h3><div class="answer-block">${LLMTrust.escapeHtml(detail.reference_answer || "Reference answer unavailable")}</div>
        <h3>Model response</h3><div class="answer-block">${LLMTrust.escapeHtml(response.model_response || "No response")}</div>
        ${detail.evaluation_explanation ? `<h3>Evaluation explanation</h3><div class="answer-block">${LLMTrust.escapeHtml(detail.evaluation_explanation)}</div>` : ""}
        ${response.error_details ? `<h3>Request error</h3><div class="answer-block">${LLMTrust.escapeHtml(response.error_details)}</div>` : ""}
        <h3>Evaluation metadata</h3><pre class="answer-block">${LLMTrust.escapeHtml(JSON.stringify(evaluation.evaluation_metadata || {}, null, 2))}</pre>`;
    } catch (error) {
      LLMTrust.renderError(body, error);
    }
  }

  document.getElementById("close-response-detail").addEventListener("click", () => {
    document.getElementById("response-detail-modal").classList.remove("open");
  });
  loadExperiments().catch(error => LLMTrust.renderError(experimentSelect, error));
})();
