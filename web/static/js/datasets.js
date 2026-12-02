(async function () {
  const target = document.getElementById("dataset-registry");
  try {
    const data = await LLMTrust.get("/api/datasets");
    target.innerHTML = `
      <div class="kpi-grid" style="margin:16px">
        <div class="kpi"><span class="kpi-label">Total questions</span><span class="kpi-value">${data.total}</span></div>
        ${Object.entries(data.datasets).map(([name, count]) => `<div class="kpi"><span class="kpi-label">${LLMTrust.escapeHtml(name)}</span><span class="kpi-value">${count}</span></div>`).join("")}
      </div>
      <div class="panel-body"><h2 class="panel-title">Categories</h2><div class="table-wrap"><table class="data-table"><thead><tr><th>Category</th><th>Questions</th></tr></thead><tbody>${Object.entries(data.categories).sort((a,b) => b[1]-a[1]).map(([name,count]) => `<tr><td>${LLMTrust.escapeHtml(name)}</td><td class="numeric">${count}</td></tr>`).join("")}</tbody></table></div>${data.errors.length ? `<p class="field-error">${LLMTrust.escapeHtml(data.errors.join(" "))}</p>` : ""}</div>`;
    const analytics = await LLMTrust.get("/api/analytics/datasets");
    const items = analytics.datasets || [];
    const hasMetrics = items.some(item =>
      item.metrics.accuracy.value != null || item.metrics.reference_mismatch_rate.value != null
    );
    if (hasMetrics && window.Plotly) {
      Plotly.newPlot("dataset-chart", [
        { x: items.map(item => item.dataset), y: items.map(item => item.metrics.accuracy.value), name: "Accuracy", type: "bar" },
        { x: items.map(item => item.dataset), y: items.map(item => item.metrics.reference_mismatch_rate.value), name: "Reference-mismatch proxy", type: "bar" }
      ], {
        barmode: "group",
        margin: { t: 20, r: 16, b: 60, l: 48 },
        yaxis: { title: "Percent", range: [0, 100] }
      }, { responsive: true, displayModeBar: false });
    } else {
      document.getElementById("dataset-chart").innerHTML = `<div class="empty-state"><div class="empty-state-inner"><i data-lucide="database"></i><h3>Outcome metrics unavailable</h3><p>Persisted correctness and reference-match labels are required; missing labels are not treated as zero.</p></div></div>`;
    }
  } catch (error) {
    LLMTrust.renderError(target, error);
  }
  if (window.lucide) window.lucide.createIcons();
})();
