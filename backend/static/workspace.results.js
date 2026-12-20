/* ==========================================================================
   AutoML Workspace — Results: Run comparison and analysis tools
   ========================================================================== */
"use strict";

/**
 * Build a side-by-side comparison view for multiple runs
 * @param {Array<Object>} runs - Array of run objects from /runs API
 * @returns {HTMLElement} DOM element containing comparison view
 */
function buildRunComparison(runs) {
  if (!runs || !Array.isArray(runs) || runs.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'empty';
    empty.innerHTML = '<p>No runs to compare yet. Start your first experiment to begin.</p>';
    return empty;
  }

  const container = document.createElement('div');
  container.className = 'run-comparison';

  // Header
  const header = document.createElement('div');
  header.className = 'sect-h';
  header.innerHTML = `
    <h2>Run Comparison</h2>
    <p class="hint">${runs.length} run${runs.length !== 1 ? 's' : ''} in this project</p>
  `;
  container.appendChild(header);

  // Comparison table
  const tableWrap = document.createElement('div');
  tableWrap.className = 'card flush';
  tableWrap.style.marginBottom = 'var(--s4)';

  let tableHTML = `
    <div class="tbl-scroll">
      <table class="tbl">
        <thead>
          <tr>
            <th>Run ID</th>
            <th>Goal</th>
            <th>Best Model</th>
            <th>Target Metric</th>
            <th>Iterations</th>
            <th>Status</th>
            <th>Started</th>
          </tr>
        </thead>
        <tbody>
  `;

  runs.forEach(run => {
    const best = run.best || {};
    const config = run.config || {};
    const metric = best.target_metric !== undefined ? num(best.target_metric) : '—';
    const iterations = run.iterations ? run.iterations.length : 0;

    tableHTML += `
      <tr class="clickable" data-run="${esc(run.run_id)}">
        <td class="mono">${esc(run.run_id)}</td>
        <td>${esc(config.goal || '—')}</td>
        <td>${esc(modelName(best.model) || '—')}</td>
        <td class="num">${metric}</td>
        <td class="num">${nf(iterations)}</td>
        <td>${statusBadge(run.status)}</td>
        <td>${ago(run.started_at)}</td>
      </tr>
    `;
  });

  tableHTML += '</tbody></table></div>';
  tableWrap.innerHTML = tableHTML;
  container.appendChild(tableWrap);

  // Add click handlers to rows
  setTimeout(() => {
    tableWrap.querySelectorAll('tr[data-run]').forEach(row => {
      row.addEventListener('click', () => {
        const runId = row.dataset.run;
        window.location.hash = `#/projects/${sel.projectId}/run/${runId}`;
      });
    });
  }, 0);

  // Charts section
  if (runs.filter(r => r.best && r.best.target_metric !== undefined).length > 1) {
    const chartsSection = document.createElement('div');
    chartsSection.className = 'sect';
    chartsSection.innerHTML = `
      <div class="sect-h">
        <h3>Performance Comparison</h3>
        <p class="hint">Target metric progression across all runs</p>
      </div>
      <div class="card">
        <div style="height: 300px; position: relative;">
          <canvas id="runComparisonChart"></canvas>
        </div>
      </div>
    `;
    container.appendChild(chartsSection);

    // Render chart after DOM insertion
    setTimeout(() => {
      const canvas = document.getElementById('runComparisonChart');
      if (canvas) {
        buildRunComparisonChart(runs);
      }
    }, 0);
  }

  return container;
}

/**
 * Build a chart comparing target metrics across runs
 * @param {Array<Object>} runs - Array of run objects
 * @returns {Chart|null} Chart.js instance or null on error
 */
function buildRunComparisonChart(runs) {
  const validRuns = runs.filter(r => r.best && r.best.target_metric !== undefined);

  if (validRuns.length === 0) {
    console.warn('buildRunComparisonChart: no runs with valid target metrics');
    return null;
  }

  const colors = getChartColors();
  const palette = getColorPalette(validRuns.length);

  // Prepare datasets - one per run showing iteration progression
  const datasets = validRuns.map((run, idx) => {
    const iterations = run.iterations || [];
    const data = iterations
      .filter(it => it.target_metric !== undefined)
      .map(it => ({ x: it.iteration, y: it.target_metric }));

    return {
      label: run.run_id,
      data: data,
      borderColor: palette[idx],
      backgroundColor: palette[idx],
      borderWidth: 2,
      pointRadius: 3,
      pointHoverRadius: 5,
      tension: 0.3,
      fill: false
    };
  });

  return createLineChart('runComparisonChart', [], datasets, {
    plugins: {
      legend: {
        display: true,
        position: 'top'
      },
      tooltip: {
        callbacks: {
          title: (context) => {
            return `Run: ${context[0].dataset.label}`;
          },
          label: (context) => {
            return `Iteration ${context.parsed.x}, Metric: ${context.parsed.y.toFixed(4)}`;
          }
        }
      }
    },
    scales: {
      x: {
        type: 'linear',
        title: {
          display: true,
          text: 'Iteration',
          color: colors.text2
        },
        ticks: {
          stepSize: 1
        }
      },
      y: {
        title: {
          display: true,
          text: 'Target Metric',
          color: colors.text2
        }
      }
    }
  });
}

/**
 * Render an iteration detail modal
 * @param {Object} iteration - Iteration object with metrics, model, etc.
 * @param {string} runId - Run ID for context
 */
function renderIterationDetail(iteration, runId) {
  if (!iteration) {
    console.warn('renderIterationDetail: iteration object is null');
    return;
  }

  // Create modal overlay
  const overlay = document.createElement('div');
  overlay.id = 'iterationDetailOverlay';
  overlay.className = 'overlay';
  overlay.style.cssText = 'position:fixed;top:0;left:0;right:0;bottom:0;background:rgba(0,0,0,0.75);z-index:9999;display:flex;align-items:center;justify-content:center;padding:var(--s4);';

  const modal = document.createElement('div');
  modal.className = 'card';
  modal.style.cssText = 'max-width:900px;width:100%;max-height:90vh;overflow-y:auto;';

  // Header
  const header = document.createElement('div');
  header.className = 'card-h';
  header.innerHTML = `
    <h2>Iteration ${iteration.iteration !== undefined ? iteration.iteration + 1 : '?'} — ${esc(modelName(iteration.model || 'Unknown'))}</h2>
    <button class="xbtn" id="closeIterationModal" type="button" aria-label="Close">✕</button>
  `;
  modal.appendChild(header);

  // Body content
  const body = document.createElement('div');
  body.style.padding = 'var(--s4)';

  // Metrics section
  const metricsSection = document.createElement('div');
  metricsSection.style.marginBottom = 'var(--s4)';
  metricsSection.innerHTML = '<h3>Metrics</h3>';

  const metrics = iteration.metrics || {};
  const metricsTable = document.createElement('dl');
  metricsTable.className = 'kv';

  Object.entries(metrics).forEach(([key, value]) => {
    const dt = document.createElement('dt');
    dt.textContent = metricLabel(key);
    const dd = document.createElement('dd');
    dd.textContent = num(value);
    metricsTable.appendChild(dt);
    metricsTable.appendChild(dd);
  });

  if (iteration.target_metric !== undefined) {
    const dt = document.createElement('dt');
    dt.innerHTML = '<strong>Target Metric</strong>';
    const dd = document.createElement('dd');
    dd.innerHTML = `<strong>${num(iteration.target_metric)}</strong>`;
    metricsTable.appendChild(dt);
    metricsTable.appendChild(dd);
  }

  metricsSection.appendChild(metricsTable);
  body.appendChild(metricsSection);

  // Hyperparameters section
  if (iteration.params && Object.keys(iteration.params).length > 0) {
    const paramsSection = document.createElement('div');
    paramsSection.style.marginBottom = 'var(--s4)';
    paramsSection.innerHTML = '<h3>Hyperparameters</h3>';

    const paramsTable = document.createElement('dl');
    paramsTable.className = 'kv';

    Object.entries(iteration.params).forEach(([key, value]) => {
      const dt = document.createElement('dt');
      dt.textContent = key;
      const dd = document.createElement('dd');
      dd.textContent = String(value);
      paramsTable.appendChild(dt);
      paramsTable.appendChild(dd);
    });

    paramsSection.appendChild(paramsTable);
    body.appendChild(paramsSection);
  }

  // Feature Importance chart
  if (iteration.feature_importance && Object.keys(iteration.feature_importance).length > 0) {
    const fiSection = document.createElement('div');
    fiSection.style.marginBottom = 'var(--s4)';
    fiSection.innerHTML = `
      <h3>Feature Importance</h3>
      <div style="height: 300px; position: relative; margin-top: var(--s3);">
        <canvas id="iterationFIChart"></canvas>
      </div>
    `;
    body.appendChild(fiSection);

    // Render chart after DOM insertion
    setTimeout(() => {
      buildFeatureImportanceChart('iterationFIChart', iteration.feature_importance);
    }, 0);
  }

  // Additional info
  const infoSection = document.createElement('div');
  infoSection.innerHTML = `
    <h3>Additional Information</h3>
    <dl class="kv">
      <dt>Training Time</dt>
      <dd>${dur(iteration.training_time_seconds)}</dd>
      ${iteration.target_met !== undefined ? `
        <dt>Target Met</dt>
        <dd>${iteration.target_met ? '<span class="badge ok">Yes</span>' : '<span class="badge">No</span>'}</dd>
      ` : ''}
      ${iteration.n_features !== undefined ? `
        <dt>Features Used</dt>
        <dd>${nf(iteration.n_features)}</dd>
      ` : ''}
    </dl>
  `;
  body.appendChild(infoSection);

  modal.appendChild(body);
  overlay.appendChild(modal);
  document.body.appendChild(overlay);

  // Close handlers
  document.getElementById('closeIterationModal').addEventListener('click', closeIterationModal);
  overlay.addEventListener('click', (e) => {
    if (e.target === overlay) closeIterationModal();
  });

  // ESC key to close
  const escHandler = (e) => {
    if (e.key === 'Escape') {
      closeIterationModal();
      document.removeEventListener('keydown', escHandler);
    }
  };
  document.addEventListener('keydown', escHandler);
}

/**
 * Close and remove the iteration detail modal
 */
function closeIterationModal() {
  const overlay = document.getElementById('iterationDetailOverlay');
  if (overlay) {
    overlay.remove();
  }
}

/**
 * Render research provenance showing paper → feature → impact chain
 * @param {Array<Object>} featureHistory - Array of feature objects with paper info
 * @param {Object} bestIteration - Best iteration containing feature_importance
 * @returns {HTMLElement} DOM element containing provenance view
 */
function renderResearchProvenance(featureHistory, bestIteration) {
  const container = document.createElement('div');
  container.className = 'research-provenance';

  if (!featureHistory || featureHistory.length === 0) {
    container.innerHTML = '<div class="empty"><p>No research features have been engineered yet.</p></div>';
    return container;
  }

  const featureImportance = (bestIteration && bestIteration.feature_importance) || {};

  featureHistory.forEach((feat, idx) => {
    const card = document.createElement('div');
    card.className = 'card';
    card.style.marginBottom = 'var(--s3)';

    const importance = featureImportance[feat.name];
    const hasImpact = importance !== undefined && importance !== null;

    card.innerHTML = `
      <div class="card-h">
        <div>
          <h3 style="margin:0;font-size:14px;color:var(--text)">
            ${feat.paper_title ? esc(feat.paper_title) : 'Research Paper'}
          </h3>
          ${feat.paper_id ? `<a href="https://arxiv.org/abs/${esc(feat.paper_id)}" target="_blank" rel="noopener" style="font-size:12px;color:var(--accent)">arxiv:${esc(feat.paper_id)}</a>` : ''}
        </div>
      </div>
      <div style="padding:var(--s3)">
        <dl class="kv">
          <dt>Technique</dt>
          <dd>${esc(feat.technique || 'N/A')}</dd>
          <dt>Feature Created</dt>
          <dd><code>${esc(feat.name)}</code></dd>
          <dt>Impact (Feature Importance)</dt>
          <dd>${hasImpact ? num(importance, 4) : '<span class="muted">Not used in best model</span>'}</dd>
        </dl>
      </div>
    `;

    container.appendChild(card);
  });

  return container;
}

// Make functions globally available
window.buildRunComparison = buildRunComparison;
window.buildRunComparisonChart = buildRunComparisonChart;
window.renderIterationDetail = renderIterationDetail;
window.closeIterationModal = closeIterationModal;
window.renderResearchProvenance = renderResearchProvenance;
