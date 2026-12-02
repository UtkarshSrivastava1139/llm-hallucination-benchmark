(async function () {
  const target = document.getElementById("report-list");
  try {
    const data = await LLMTrust.get("/api/reports");
    if (!data.reports.length) {
      target.innerHTML = `<div class="empty-state"><div class="empty-state-inner"><i data-lucide="file-chart-column"></i><h3>No reports available</h3><p>Complete an experiment to enable JSON and CSV exports.</p></div></div>`;
    } else {
      target.innerHTML = `<div class="table-wrap"><table class="data-table"><thead><tr><th>Report</th><th>Status</th><th>Models / datasets</th><th>Responses / evaluations</th><th>Completed</th><th>Downloads</th></tr></thead><tbody>${data.reports.map(item => `
        <tr><td>${LLMTrust.escapeHtml(item.name || item.experiment_id)}<div class="text-muted">${LLMTrust.escapeHtml(item.experiment_id)}</div></td><td><span class="badge ${item.status === "completed" ? "badge-success" : item.status === "failed" ? "badge-danger" : "badge-warning"}">${LLMTrust.escapeHtml(item.status)}</span></td>
        <td>${LLMTrust.escapeHtml((item.models || []).map(model => `${model.provider || ""}/${model.model_id || ""}`).join(", ") || "Not recorded")}<div class="text-muted">${LLMTrust.escapeHtml((item.datasets || []).join(", ") || "All datasets")}</div></td>
        <td class="numeric">${item.response_count} / ${item.evaluation_count}</td><td>${LLMTrust.escapeHtml(item.completed_at || "In progress")}</td>
        <td><div class="toolbar"><a class="button" href="/api/reports/${encodeURIComponent(item.experiment_id)}/json">JSON</a><a class="button" href="/api/reports/${encodeURIComponent(item.experiment_id)}/csv">CSV</a><a class="button" href="/api/reports/${encodeURIComponent(item.experiment_id)}/markdown">Markdown</a></div></td></tr>`).join("")}</tbody></table></div>`;
    }
  } catch (error) {
    LLMTrust.renderError(target, error);
  }
  if (window.lucide) window.lucide.createIcons();
})();
