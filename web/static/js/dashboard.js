(async function () {
  const kpis = document.getElementById("overview-kpis");
  const recent = document.getElementById("overview-recent");
  const metrics = document.getElementById("overview-metrics");
  const modelTable = document.getElementById("overview-models");
  try {
    const data = await LLMTrust.get("/api/dashboard");
    const overall = data.overall || {};
    const accuracy = overall.accuracy || {};
    kpis.innerHTML = `
      <div class="kpi"><span class="kpi-label">Experiments</span><span class="kpi-value">${data.total_experiments}</span></div>
      <div class="kpi"><span class="kpi-label">Responses</span><span class="kpi-value">${data.total_responses}</span></div>
      <div class="kpi"><span class="kpi-label">Models evaluated</span><span class="kpi-value">${data.models_evaluated}</span></div>
      <div class="kpi"><span class="kpi-label">Responses in accuracy denominator</span><span class="kpi-value">${accuracy.denominator}</span></div>
      <div class="kpi"><span class="kpi-label">All-question accuracy</span><span class="kpi-value">${LLMTrust.formatPercent(accuracy.value)}</span><span class="kpi-detail">${accuracy.correct} correct / ${accuracy.denominator} responses</span></div>`;

    if (!data.recent_experiments.length) {
      recent.innerHTML = `<div class="empty-state"><div class="empty-state-inner"><i data-lucide="flask-conical"></i><h3>No experiments yet</h3><p>Run a benchmark to populate this workspace.</p><a class="button button-primary" href="/experiments">Open experiments</a></div></div>`;
    } else {
      recent.innerHTML = `<div class="table-wrap"><table class="data-table"><thead><tr><th>Experiment</th><th>Status</th><th>Responses</th><th>Evaluated labels</th></tr></thead><tbody>${data.recent_experiments.map(item => `
        <tr><td><a href="/experiments?experiment=${encodeURIComponent(item.experiment_id)}">${LLMTrust.escapeHtml(item.name || item.experiment_id)}</a></td><td><span class="badge ${item.status === "completed" ? "badge-success" : item.status === "failed" ? "badge-danger" : "badge-warning"}">${LLMTrust.escapeHtml(item.status)}</span></td><td class="numeric">${item.response_count}</td><td class="numeric">${item.labelled_response_count}</td></tr>`).join("")}</tbody></table></div>`;
    }
    const mismatch = overall.reference_mismatch_rate || {};
    const consistency = overall.consistency || {};
    const sensitivity = overall.prompt_sensitivity || {};
    const attemptedAccuracy = overall.attempted_accuracy || {};
    const latency = overall.latency || {};
    metrics.innerHTML = `
      <div class="model-row"><span>Reference-mismatch proxy <small>(${mismatch.reference_mismatches} / ${mismatch.denominator} classified)</small></span><strong>${LLMTrust.formatPercent(mismatch.value)}</strong></div>
      <div class="model-row"><span>Attempted accuracy <small>(${attemptedAccuracy.correct} / ${attemptedAccuracy.denominator} factual attempts)</small></span><strong>${LLMTrust.formatPercent(attemptedAccuracy.value)}</strong></div>
      <div class="model-row"><span>Consistency <small>(${consistency.groups} repeated groups)</small></span><strong>${LLMTrust.formatPercent(consistency.value)}</strong></div>
      <div class="model-row"><span>Answer change rate <small>(${sensitivity.groups} prompt groups)</small></span><strong>${LLMTrust.formatPercent(sensitivity.answer_change_rate)}</strong></div>
      <div class="model-row"><span>Average latency <small>(${latency.count} responses)</small></span><strong>${latency.mean == null ? "—" : `${LLMTrust.formatNumber(latency.mean, 3)} s`}</strong></div>
      <div class="model-row"><span>Data quality <small>${overall.answered_count} answered · ${overall.error_count} errors · ${overall.empty_response_count} empty · ${overall.unclassified_count} unclassified</small></span><strong>${LLMTrust.formatPercent(accuracy.coverage_percent)} coverage</strong></div>
      <p class="field-help">Reference mismatch is a deterministic lexical proxy, not a claim-level hallucination judgment. No independent verifier is configured.</p>`;
    const modelRows = data.model_performance || [];
    if (!modelRows.length) {
      modelTable.innerHTML = `<div class="empty-state"><div class="empty-state-inner"><h3>No model results</h3><p>Models appear after benchmark responses are stored.</p></div></div>`;
    } else {
      modelTable.innerHTML = `<div class="table-wrap"><table class="data-table"><thead><tr><th>Provider / model</th><th>All-question accuracy</th><th>Reference-mismatch proxy</th><th>Consistency</th><th>Answer change</th><th>Responses</th></tr></thead><tbody>${modelRows.map(item => {
        const values = item.metrics;
        return `<tr><td>${LLMTrust.escapeHtml(`${item.provider}/${item.model_id}`)}</td><td>${LLMTrust.formatPercent(values.accuracy.value)} <span class="text-muted">(${values.accuracy.correct}/${values.accuracy.denominator})</span></td><td>${LLMTrust.formatPercent(values.reference_mismatch_rate.value)} <span class="text-muted">(${values.reference_mismatch_rate.reference_mismatches}/${values.reference_mismatch_rate.denominator})</span></td><td>${LLMTrust.formatPercent(values.consistency.value)}</td><td>${LLMTrust.formatPercent(values.prompt_sensitivity.answer_change_rate)}</td><td class="numeric">${values.response_count}</td></tr>`;
      }).join("")}</tbody></table></div>`;
    }
    const trend = await LLMTrust.get("/api/analytics/trends?limit=30");
    const trendItems = trend.trends || [];
    if (trendItems.some(item => item.accuracy != null || item.reference_mismatch != null) && window.Plotly) {
      Plotly.newPlot("overview-trend", [
        { x: trendItems.map(item => item.name || item.experiment_id), y: trendItems.map(item => item.accuracy), name: "Accuracy", type: "scatter", mode: "lines+markers" },
        { x: trendItems.map(item => item.name || item.experiment_id), y: trendItems.map(item => item.reference_mismatch), name: "Reference-mismatch proxy", type: "scatter", mode: "lines+markers" }
      ], {
        margin: { t: 12, r: 12, b: 70, l: 44 },
        yaxis: { title: "Percent", range: [0, 100] },
        legend: { orientation: "h" },
        plot_bgcolor: "#fff",
        paper_bgcolor: "#fff"
      }, { responsive: true, displayModeBar: false });
    } else {
      document.getElementById("overview-trend").innerHTML = `<div class="empty-state"><div class="empty-state-inner"><h3>Trend unavailable</h3><p>At least one persisted evaluation label per experiment is needed to plot a metric.</p></div></div>`;
    }
  } catch (error) {
    LLMTrust.renderError(kpis, error);
    LLMTrust.renderError(recent, error);
    LLMTrust.renderError(metrics, error);
    LLMTrust.renderError(modelTable, error);
  }
  if (window.lucide) window.lucide.createIcons();
})();
