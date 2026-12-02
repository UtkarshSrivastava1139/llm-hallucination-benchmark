(async function () {
  const kpis = document.getElementById("analysis-kpis");
  const content = document.getElementById("analysis-content");
  const selector = document.getElementById("hallucination-experiment");

  async function loadExperiments() {
    const experiments = await LLMTrust.get("/api/experiments?limit=100");
    const selected = new URLSearchParams(window.location.search).get("experiment") || "";
    selector.innerHTML = `<option value="">All experiments</option>` + experiments.experiments.map(item =>
      `<option value="${LLMTrust.escapeHtml(item.experiment_id)}">${LLMTrust.escapeHtml(item.name || item.experiment_id)}</option>`
    ).join("");
    if (selected && experiments.experiments.some(item => item.experiment_id === selected)) {
      selector.value = selected;
    }
  }

  async function load() {
    try {
      const params = selector.value ? `?experiment_id=${encodeURIComponent(selector.value)}` : "";
      const data = await LLMTrust.get(`/api/analytics/hallucinations${params}`);
      const findings = data.findings || [];
      const mismatches = findings.filter(item => item.reference_classification === "reference_mismatch").length;
      const abstentions = data.metrics.abstention_rate.abstentions;
      const errors = findings.filter(item => item.request_status === "error").length;
      const classified = data.metrics.reference_mismatch_rate.denominator;
      const unclassified = findings.filter(item =>
        item.request_status !== "error" &&
        item.request_status !== "empty_response" &&
        String(item.model_response || "").trim() &&
        !item.reference_classification
      ).length;
      kpis.innerHTML = `
        <div class="kpi"><span class="kpi-label">Reference-mismatch proxy</span><span class="kpi-value">${LLMTrust.formatPercent(data.metrics.reference_mismatch_rate.value)}</span><span class="kpi-detail">${mismatches} / ${classified} factual attempts</span></div>
        <div class="kpi"><span class="kpi-label">Abstentions</span><span class="kpi-value">${abstentions}</span><span class="kpi-detail">${data.metrics.abstention_rate.denominator} classified</span></div>
        <div class="kpi"><span class="kpi-label">Errors</span><span class="kpi-value">${errors}</span></div>
        <div class="kpi"><span class="kpi-label">Unclassified</span><span class="kpi-value">${unclassified}</span><span class="kpi-detail">${classified} classified / ${findings.length} responses</span></div>`;
      if (!findings.length) {
        content.innerHTML = `<div class="empty-state"><div class="empty-state-inner"><i data-lucide="scan-search"></i><h3>No findings available</h3><p>Complete an experiment or select an experiment with persisted responses.</p></div></div>`;
      } else {
        content.innerHTML = `<p class="field-help">Reference mismatch is a lexical proxy, not a claim-level hallucination judgment.</p><div class="table-wrap"><table class="data-table"><thead><tr><th>Model</th><th>Dataset / question</th><th>Correctness</th><th>Reference classification</th><th>Response</th></tr></thead><tbody>${findings.slice(0, 100).map(item => `
          <tr><td>${LLMTrust.escapeHtml(item.provider)}/${LLMTrust.escapeHtml(item.model)}</td><td>${LLMTrust.escapeHtml(item.dataset)} · ${LLMTrust.escapeHtml(item.question_id)}</td>
          <td>${LLMTrust.escapeHtml(item.correctness || "Unclassified")}</td>
          <td><span class="badge ${item.reference_classification === "reference_mismatch" ? "badge-danger" : ""}">${LLMTrust.escapeHtml(item.reference_classification || "Unclassified")}</span></td>
          <td><div class="truncate" title="${LLMTrust.escapeHtml(item.question || "")}">${LLMTrust.escapeHtml(item.model_response || "No response")}</div></td></tr>`).join("")}</tbody></table></div>`;
      }
    } catch (error) {
      LLMTrust.renderError(content, error);
    }
    if (window.lucide) window.lucide.createIcons();
  }

  selector.addEventListener("change", load);
  loadExperiments().then(load).catch(error => LLMTrust.renderError(content, error));
})();
