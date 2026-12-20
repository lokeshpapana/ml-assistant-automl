/* ==========================================================================
   AutoML Workspace — Charts: Chart.js integration and visualization utilities
   Provides reusable chart builders for metrics, feature importance, and model comparison
   ========================================================================== */
"use strict";

/* ------------------------------------------------------------------ utilities */

/**
 * Extract color variables from CSS for consistent theming
 */
function getChartColors() {
  const style = getComputedStyle(document.documentElement);
  return {
    accent: style.getPropertyValue('--accent').trim() || '#7C6CFF',
    accent2: style.getPropertyValue('--accent-2').trim() || '#9C90FF',
    text: style.getPropertyValue('--text').trim() || '#F7F7F8',
    text2: style.getPropertyValue('--text-2').trim() || '#A6A6AD',
    text3: style.getPropertyValue('--text-3').trim() || '#74747C',
    ok: style.getPropertyValue('--ok').trim() || '#3FB950',
    warn: style.getPropertyValue('--warn').trim() || '#D29922',
    bad: style.getPropertyValue('--bad').trim() || '#F85149',
    panel: style.getPropertyValue('--panel').trim() || '#0E0E0E',
    line: style.getPropertyValue('--line').trim() || 'rgba(255, 255, 255, 0.065)',
  };
}

/**
 * Generate a color palette for multiple datasets
 */
function getColorPalette(count) {
  const colors = getChartColors();
  const palette = [
    colors.accent,
    colors.ok,
    colors.warn,
    colors.accent2,
    '#FF6B9D',
    '#4ECDC4',
    '#FFD93D',
    '#6BCF7F',
  ];

  // If we need more colors than available, generate variations
  if (count > palette.length) {
    for (let i = palette.length; i < count; i++) {
      palette.push(`hsl(${(i * 137.5) % 360}, 65%, 60%)`);
    }
  }

  return palette.slice(0, count);
}

/**
 * Map model names to consistent colors
 */
function getModelColor(modelName) {
  const colors = getChartColors();
  const modelColorMap = {
    'random_forest': colors.ok,
    'rf': colors.ok,
    'xgboost': colors.accent,
    'xgb': colors.accent,
    'lightgbm': colors.accent2,
    'lgbm': colors.accent2,
    'gradient_boosting': colors.warn,
    'gb': colors.warn,
    'logistic_regression': '#FF6B9D',
    'lr': '#FF6B9D',
    'linear_regression': '#4ECDC4',
    'svm': '#FFD93D',
    'neural_network': '#6BCF7F',
    'nn': '#6BCF7F',
    'decision_tree': '#FF9A56',
    'dt': '#FF9A56',
    'ridge': '#8B9DC3',
  };

  const normalized = String(modelName || '').toLowerCase().replace(/[-_\s]+/g, '_');
  return modelColorMap[normalized] || colors.text2;
}

/**
 * Default Chart.js options matching workspace theme
 */
function getDefaultChartOptions() {
  const colors = getChartColors();

  return {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        labels: {
          color: colors.text2,
          font: {
            family: '-apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, Helvetica, Arial, sans-serif',
            size: 12,
            weight: '500',
          },
          padding: 12,
          usePointStyle: true,
          pointStyle: 'circle',
        },
      },
      tooltip: {
        backgroundColor: colors.panel,
        titleColor: colors.text,
        bodyColor: colors.text2,
        borderColor: colors.line,
        borderWidth: 1,
        padding: 10,
        cornerRadius: 8,
        titleFont: {
          size: 13,
          weight: '600',
        },
        bodyFont: {
          size: 12,
        },
      },
    },
    scales: {
      x: {
        grid: {
          color: colors.line,
          drawBorder: false,
        },
        ticks: {
          color: colors.text3,
          font: {
            size: 11,
          },
        },
      },
      y: {
        grid: {
          color: colors.line,
          drawBorder: false,
        },
        ticks: {
          color: colors.text3,
          font: {
            size: 11,
          },
        },
      },
    },
  };
}

/* ------------------------------------------------------------------ chart builders */

/**
 * Create a line chart for time-series metrics
 * @param {string} canvasId - ID of the canvas element
 * @param {Array<string|number>} labels - X-axis labels
 * @param {Array<Object>} datasets - Array of dataset objects with {label, data, ...options}
 * @param {Object} options - Additional Chart.js options to merge
 * @returns {Chart|null} Chart.js instance or null if canvas not found
 */
function createLineChart(canvasId, labels, datasets, options) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) {
    console.warn(`Canvas element with id "${canvasId}" not found`);
    return null;
  }

  // Handle null/undefined inputs gracefully
  if (!labels || !Array.isArray(labels) || labels.length === 0) {
    console.warn('createLineChart: labels array is empty or invalid');
    return null;
  }

  if (!datasets || !Array.isArray(datasets) || datasets.length === 0) {
    console.warn('createLineChart: datasets array is empty or invalid');
    return null;
  }

  const colors = getChartColors();
  const colorPalette = getColorPalette(datasets.length);

  // Process datasets with defaults
  const processedDatasets = datasets.map((dataset, idx) => {
    const color = dataset.borderColor || colorPalette[idx];
    return {
      label: dataset.label || `Series ${idx + 1}`,
      data: dataset.data || [],
      borderColor: color,
      backgroundColor: color,
      borderWidth: 2,
      pointRadius: 4,
      pointHoverRadius: 6,
      pointBackgroundColor: color,
      pointBorderColor: colors.panel,
      pointBorderWidth: 2,
      tension: 0.3,
      fill: false,
      ...dataset,
    };
  });

  const defaultOptions = getDefaultChartOptions();
  const mergedOptions = {
    ...defaultOptions,
    ...options,
    plugins: {
      ...defaultOptions.plugins,
      ...(options?.plugins || {}),
    },
    scales: {
      ...defaultOptions.scales,
      ...(options?.scales || {}),
    },
  };

  // Destroy existing chart if any
  if (canvas.chart) {
    canvas.chart.destroy();
  }

  const chart = new Chart(canvas, {
    type: 'line',
    data: {
      labels: labels,
      datasets: processedDatasets,
    },
    options: mergedOptions,
  });

  // Store reference for cleanup
  canvas.chart = chart;

  return chart;
}

/**
 * Create a horizontal bar chart (useful for feature importance)
 * @param {string} canvasId - ID of the canvas element
 * @param {Array<string>} labels - Y-axis labels (feature names)
 * @param {Array<number>} data - Values for each label
 * @param {Object} options - Additional Chart.js options to merge
 * @returns {Chart|null} Chart.js instance or null if canvas not found
 */
function createBarChart(canvasId, labels, data, options) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) {
    console.warn(`Canvas element with id "${canvasId}" not found`);
    return null;
  }

  // Handle null/undefined inputs gracefully
  if (!labels || !Array.isArray(labels) || labels.length === 0) {
    console.warn('createBarChart: labels array is empty or invalid');
    return null;
  }

  if (!data || !Array.isArray(data) || data.length === 0) {
    console.warn('createBarChart: data array is empty or invalid');
    return null;
  }

  const colors = getChartColors();

  const defaultOptions = getDefaultChartOptions();
  const mergedOptions = {
    ...defaultOptions,
    indexAxis: 'y',
    ...options,
    plugins: {
      ...defaultOptions.plugins,
      legend: {
        display: false,
      },
      ...(options?.plugins || {}),
    },
    scales: {
      x: {
        grid: {
          color: colors.line,
          drawBorder: false,
        },
        ticks: {
          color: colors.text3,
          font: {
            size: 11,
          },
        },
      },
      y: {
        grid: {
          display: false,
          drawBorder: false,
        },
        ticks: {
          color: colors.text2,
          font: {
            size: 12,
            weight: '500',
          },
        },
      },
      ...(options?.scales || {}),
    },
  };

  // Destroy existing chart if any
  if (canvas.chart) {
    canvas.chart.destroy();
  }

  const chart = new Chart(canvas, {
    type: 'bar',
    data: {
      labels: labels,
      datasets: [{
        data: data,
        backgroundColor: colors.accent,
        borderColor: colors.accent,
        borderWidth: 0,
        borderRadius: 4,
      }],
    },
    options: mergedOptions,
  });

  // Store reference for cleanup
  canvas.chart = chart;

  return chart;
}

/**
 * Create a scatter chart for model comparison
 * @param {string} canvasId - ID of the canvas element
 * @param {Array<Object>} datasets - Array of dataset objects with {label, data: [{x, y}], ...}
 * @param {Object} options - Additional Chart.js options to merge
 * @returns {Chart|null} Chart.js instance or null if canvas not found
 */
function createScatterChart(canvasId, datasets, options) {
  const canvas = document.getElementById(canvasId);
  if (!canvas) {
    console.warn(`Canvas element with id "${canvasId}" not found`);
    return null;
  }

  // Handle null/undefined inputs gracefully
  if (!datasets || !Array.isArray(datasets) || datasets.length === 0) {
    console.warn('createScatterChart: datasets array is empty or invalid');
    return null;
  }

  const colors = getChartColors();
  const colorPalette = getColorPalette(datasets.length);

  // Process datasets with defaults
  const processedDatasets = datasets.map((dataset, idx) => {
    const color = dataset.backgroundColor || colorPalette[idx];
    return {
      label: dataset.label || `Model ${idx + 1}`,
      data: dataset.data || [],
      backgroundColor: color,
      borderColor: color,
      borderWidth: 2,
      pointRadius: 6,
      pointHoverRadius: 8,
      ...dataset,
    };
  });

  const defaultOptions = getDefaultChartOptions();
  const mergedOptions = {
    ...defaultOptions,
    ...options,
    plugins: {
      ...defaultOptions.plugins,
      ...(options?.plugins || {}),
    },
    scales: {
      ...defaultOptions.scales,
      ...(options?.scales || {}),
    },
  };

  // Destroy existing chart if any
  if (canvas.chart) {
    canvas.chart.destroy();
  }

  const chart = new Chart(canvas, {
    type: 'scatter',
    data: {
      datasets: processedDatasets,
    },
    options: mergedOptions,
  });

  // Store reference for cleanup
  canvas.chart = chart;

  return chart;
}

/* ------------------------------------------------------------------ domain-specific builders */

/**
 * Build a metric progression chart from iterations data
 * @param {string} canvasId - ID of the canvas element
 * @param {Array<Object>} iterations - Array of iteration objects with {iteration, model, metrics, target_metric}
 * @returns {Chart|null} Chart.js instance or null on error
 */
function buildMetricChart(canvasId, iterations) {
  if (!iterations || !Array.isArray(iterations) || iterations.length === 0) {
    console.warn('buildMetricChart: iterations array is empty or invalid');
    return null;
  }

  // Extract iteration numbers and target metrics
  const labels = [];
  const data = [];
  const models = [];

  iterations.forEach((iter) => {
    if (iter && typeof iter === 'object') {
      const iterNum = iter.iteration !== undefined ? iter.iteration : labels.length + 1;
      const targetMetric = iter.target_metric;

      labels.push(iterNum);
      data.push(targetMetric !== undefined && targetMetric !== null && isFinite(targetMetric) ? targetMetric : null);
      models.push(iter.model || 'unknown');
    }
  });

  if (labels.length === 0) {
    console.warn('buildMetricChart: no valid iteration data found');
    return null;
  }

  const colors = getChartColors();

  return createLineChart(canvasId, labels, [{
    label: 'Target Metric',
    data: data,
    borderColor: colors.accent,
    backgroundColor: colors.accent,
  }], {
    plugins: {
      tooltip: {
        callbacks: {
          title: (context) => {
            const index = context[0].dataIndex;
            return `Iteration ${labels[index]} - ${models[index] || 'unknown'}`;
          },
          label: (context) => {
            return `Target Metric: ${context.parsed.y !== null ? context.parsed.y.toFixed(4) : 'N/A'}`;
          },
        },
      },
    },
    scales: {
      x: {
        title: {
          display: true,
          text: 'Iteration',
          color: colors.text2,
          font: {
            size: 12,
            weight: '500',
          },
        },
      },
      y: {
        title: {
          display: true,
          text: 'Target Metric',
          color: colors.text2,
          font: {
            size: 12,
            weight: '500',
          },
        },
      },
    },
  });
}

/**
 * Build a feature importance horizontal bar chart
 * @param {string} canvasId - ID of the canvas element
 * @param {Object} importance - Object mapping feature names to importance scores
 * @returns {Chart|null} Chart.js instance or null on error
 */
function buildFeatureImportanceChart(canvasId, importance) {
  if (!importance || typeof importance !== 'object') {
    console.warn('buildFeatureImportanceChart: importance object is invalid');
    return null;
  }

  // Convert object to array and sort by absolute value descending
  const entries = Object.entries(importance)
    .filter(([, value]) => value !== null && value !== undefined && isFinite(Number(value)))
    .map(([key, value]) => ({ feature: key, score: Number(value) }))
    .sort((a, b) => Math.abs(b.score) - Math.abs(a.score))
    .slice(0, 15); // Limit to top 15

  if (entries.length === 0) {
    console.warn('buildFeatureImportanceChart: no valid feature importance data found');
    return null;
  }

  const labels = entries.map(e => {
    // Clean up feature names (remove prefixes like numeric__, categorical__)
    return e.feature.replace(/^(numeric|categorical)__/, '');
  });
  const data = entries.map(e => e.score);

  const colors = getChartColors();

  return createBarChart(canvasId, labels, data, {
    plugins: {
      tooltip: {
        callbacks: {
          label: (context) => {
            return `Importance: ${context.parsed.x.toFixed(4)}`;
          },
        },
      },
    },
    scales: {
      x: {
        title: {
          display: true,
          text: 'Importance Score',
          color: colors.text2,
          font: {
            size: 12,
            weight: '500',
          },
        },
      },
    },
  });
}

/**
 * Build a model comparison scatter plot
 * @param {string} canvasId - ID of the canvas element
 * @param {Array<Object>} iterations - Array of iteration objects with {iteration, model, target_metric}
 * @returns {Chart|null} Chart.js instance or null on error
 */
function buildModelComparisonChart(canvasId, iterations) {
  if (!iterations || !Array.isArray(iterations) || iterations.length === 0) {
    console.warn('buildModelComparisonChart: iterations array is empty or invalid');
    return null;
  }

  // Group iterations by model type
  const modelGroups = {};

  iterations.forEach((iter) => {
    if (iter && typeof iter === 'object' && iter.model) {
      const model = iter.model;
      const iterNum = iter.iteration !== undefined ? iter.iteration : null;
      const targetMetric = iter.target_metric;

      if (iterNum !== null && targetMetric !== undefined && targetMetric !== null && isFinite(targetMetric)) {
        if (!modelGroups[model]) {
          modelGroups[model] = [];
        }
        modelGroups[model].push({ x: iterNum, y: targetMetric });
      }
    }
  });

  if (Object.keys(modelGroups).length === 0) {
    console.warn('buildModelComparisonChart: no valid model comparison data found');
    return null;
  }

  // Convert to datasets array
  const datasets = Object.entries(modelGroups).map(([model, points]) => {
    const color = getModelColor(model);
    return {
      label: model,
      data: points,
      backgroundColor: color,
      borderColor: color,
    };
  });

  const colors = getChartColors();

  return createScatterChart(canvasId, datasets, {
    plugins: {
      tooltip: {
        callbacks: {
          title: (context) => {
            return context[0].dataset.label || 'Model';
          },
          label: (context) => {
            return `Iteration ${context.parsed.x}, Metric: ${context.parsed.y.toFixed(4)}`;
          },
        },
      },
    },
    scales: {
      x: {
        title: {
          display: true,
          text: 'Iteration',
          color: colors.text2,
          font: {
            size: 12,
            weight: '500',
          },
        },
        ticks: {
          stepSize: 1,
        },
      },
      y: {
        title: {
          display: true,
          text: 'Target Metric',
          color: colors.text2,
          font: {
            size: 12,
            weight: '500',
          },
        },
      },
    },
  });
}

/* ------------------------------------------------------------------ exports */

// Make functions globally available
window.createLineChart = createLineChart;
window.createBarChart = createBarChart;
window.createScatterChart = createScatterChart;
window.buildMetricChart = buildMetricChart;
window.buildFeatureImportanceChart = buildFeatureImportanceChart;
window.buildModelComparisonChart = buildModelComparisonChart;
