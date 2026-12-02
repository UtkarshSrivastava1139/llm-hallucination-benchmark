window.LLMTrust = {
  async get(url) {
    const response = await fetch(url, { headers: { "Accept": "application/json" } });
    if (!response.ok) {
      let detail = "The request could not be completed.";
      try {
        const payload = await response.json();
        detail = payload.detail || detail;
      } catch (_) {}
      throw new Error(detail);
    }
    return response.json();
  },

  escapeHtml(value) {
    const element = document.createElement("div");
    element.textContent = value == null ? "" : String(value);
    return element.innerHTML;
  },

  formatPercent(value) {
    if (value === null || value === undefined || value === "") return "—";
    const number = Number(value);
    return Number.isFinite(number) ? `${number.toFixed(2)}%` : "—";
  },

  formatNumber(value, digits = 0) {
    if (value === null || value === undefined || value === "") return "—";
    const number = Number(value);
    return Number.isFinite(number) ? number.toLocaleString(undefined, {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits
    }) : "—";
  },

  isFreeModel(model, eligibilityByModel = new Map()) {
    const key = `${model.provider}/${model.model_id}`;
    const eligibility = eligibilityByModel.get(key);
    const status = (eligibility && eligibility.status) || model.eligibility_status || "unknown";
    return ["explicitly_free", "free_tier", "free_but_rate_limited"].includes(status);
  },

  setLoading(element, label = "Loading") {
    element.innerHTML = `<div class="loading">${LLMTrust.escapeHtml(label)}</div>`;
  },

  renderError(element, error) {
    element.innerHTML = `
      <div class="empty-state">
        <div class="empty-state-inner">
          <i data-lucide="triangle-alert"></i>
          <h3>Unable to load data</h3>
          <p>${LLMTrust.escapeHtml(error.message)}</p>
          <button class="button" type="button" onclick="location.reload()">Retry</button>
        </div>
      </div>`;
    if (window.lucide) window.lucide.createIcons();
  }
};
