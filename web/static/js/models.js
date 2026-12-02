(function () {
  const target = document.getElementById("provider-list");
  const discoverButton = document.getElementById("discover-models");
  const eligibilityButton = document.getElementById("refresh-eligibility");
  const discoveryStatus = document.getElementById("discovery-status");
  const showAllModels = document.getElementById("model-show-all");
  let providers = [];
  let catalogModels = [];
  let catalogInfo = {};
  let eligibilityByModel = new Map();

  function setDiscoveryStatus(message, failed = false) {
    discoveryStatus.textContent = message;
    discoveryStatus.classList.toggle("field-error", failed);
  }

  function renderModels() {
    const visibleModels = showAllModels.checked
      ? catalogModels
      : catalogModels.filter(model => LLMTrust.isFreeModel(model, eligibilityByModel));
    target.innerHTML = `
      <div class="table-wrap"><table class="data-table"><thead><tr><th>Provider</th><th>Configuration</th><th>Models shown</th></tr></thead><tbody>${providers.map(provider => `
        <tr><td>${LLMTrust.escapeHtml(provider.name)}</td>
        <td><span class="badge ${provider.configured ? "badge-success" : "badge-warning"}">${provider.configured ? "Configured" : "Not configured"}</span></td>
        <td class="numeric">${visibleModels.filter(model => model.provider === provider.name).length}</td></tr>`).join("")}</tbody></table></div>
      ${catalogModels.length ? `<div class="panel-body"><h3>Verified catalog</h3><p class="text-muted">${catalogInfo.discovered_at ? `Last discovered ${LLMTrust.escapeHtml(catalogInfo.discovered_at)}` : "Discovery timestamp unavailable."}</p><p class="field-help">Showing ${Math.min(visibleModels.length, 200)} of ${visibleModels.length} ${showAllModels.checked ? "catalog" : "free-eligible"} models.</p>
        ${visibleModels.length ? `<div class="table-wrap"><table class="data-table"><thead><tr><th>Provider</th><th>Model</th><th>Eligibility</th><th>Evidence</th></tr></thead><tbody>${visibleModels.slice(0, 200).map(model => {
          const item = eligibilityByModel.get(`${model.provider}/${model.model_id}`);
          const status = item ? item.status : model.eligibility_status || "unknown";
          return `<tr><td>${LLMTrust.escapeHtml(model.provider)}</td><td>${LLMTrust.escapeHtml(model.model_id)}</td><td>${LLMTrust.escapeHtml(status)}</td><td>${LLMTrust.escapeHtml(item ? item.evidence || "No evidence recorded" : "Recorded during model discovery; provider access not tested.")}</td></tr>`;
        }).join("")}</tbody></table></div>` : `<p class="field-help">No free-eligible models are listed. Select “Show all models” to include paid or unverified entries.</p>`}
        <p class="field-help">Eligibility is a cost-policy classification; discovery does not guarantee that credentials or provider access will work.</p></div>` : `<div class="empty-state"><div class="empty-state-inner"><i data-lucide="boxes"></i><h3>No discovered catalog</h3><p>Run model discovery to populate verified model availability.</p></div></div>`}`;
    if (window.lucide) window.lucide.createIcons();
  }

  async function loadModels() {
    LLMTrust.setLoading(target, "Loading verified provider and model information");
    try {
      const [data, catalog, eligibility] = await Promise.all([
        LLMTrust.get("/api/models/providers"),
        LLMTrust.get("/api/models/catalog"),
        LLMTrust.get("/api/models/eligibility")
      ]);
      providers = data.providers || [];
      catalogModels = catalog.models || [];
      catalogInfo = catalog;
      eligibilityByModel = new Map(
        (eligibility.eligibility || []).map(item => [`${item.provider}/${item.model_id}`, item])
      );
      if (!eligibility.verified) {
        setDiscoveryStatus("No verified model discovery is available yet.");
      }
      renderModels();
    } catch (error) {
      LLMTrust.renderError(target, error);
    }
  }

  async function refreshDiscovery() {
    discoverButton.disabled = true;
    discoverButton.textContent = "Discovering";
    setDiscoveryStatus("Starting model discovery...");
    try {
      const accepted = await fetch("/api/models/discover", { method: "POST" });
      if (!accepted.ok) throw new Error("Unable to start model discovery.");
      for (let attempt = 0; attempt < 200; attempt += 1) {
        const status = await LLMTrust.get("/api/models/discovery");
        if (status.status === "completed") {
          setDiscoveryStatus(`Discovery completed. ${status.model_count} text models found.`);
          await loadModels();
          return;
        }
        if (status.status === "failed") {
          throw new Error(status.message || "Model discovery failed.");
        }
        setDiscoveryStatus(status.message || "Model discovery is in progress...");
        await new Promise(resolve => setTimeout(resolve, 1500));
      }
      throw new Error("Model discovery is taking longer than expected; check status again shortly.");
    } catch (error) {
      setDiscoveryStatus(error.message, true);
    } finally {
      discoverButton.disabled = false;
      discoverButton.innerHTML = '<i data-lucide="refresh-cw"></i> Refresh discovery';
      if (window.lucide) window.lucide.createIcons();
    }
  }

  async function refreshEligibility() {
    eligibilityButton.disabled = true;
    setDiscoveryStatus("Refreshing model eligibility classifications...");
    try {
      const response = await fetch("/api/models/eligibility/refresh", { method: "POST" });
      const result = await response.json();
      if (!response.ok) throw new Error(result.detail || "Unable to refresh eligibility.");
      setDiscoveryStatus(`Eligibility refreshed for ${result.eligibility.length} discovered models.`);
      await loadModels();
    } catch (error) {
      setDiscoveryStatus(error.message, true);
    } finally {
      eligibilityButton.disabled = false;
    }
  }

  discoverButton.addEventListener("click", refreshDiscovery);
  eligibilityButton.addEventListener("click", refreshEligibility);
  showAllModels.addEventListener("change", renderModels);
  loadModels();
})();
