(() => {
  const FALLBACK_OUTPUT_LABELS = [
    'Bridges',
    'Cargo',
    'CoastalLands_island',
    'Fishing',
    'LandPatches',
    'OtherShip',
    'SeaClutterWaves',
    'SeaPatches',
    'StrongFalseAlarms',
    'Tanker',
  ];

  const IMAGE_SIZE = 112;
  const RESIZE_SIZE = 128;
  const TOP_PREDICTIONS_LIMIT = 3;
  const MEAN = [0.485, 0.456, 0.406];
  const STD = [0.229, 0.224, 0.225];
  const MODEL_PATH = './assets/model/save_model_fusar_selfmodify.onnx';

  const state = {
    session: null,
    sessionPromise: null,
    selectedImage: null,
    selectedCard: null,
    sampleCards: [],
    modelBytes: null,
    uploadedObjectUrl: null,
    datasets: Array.isArray(window.SAMPLE_MANIFEST?.datasets) ? window.SAMPLE_MANIFEST.datasets : [],
    activeDatasetKey: null,
  };

  const sampleGrid = document.querySelector('#sampleGrid');
  const datasetSwitcher = document.querySelector('#datasetSwitcher');
  const sampleSectionTitle = document.querySelector('#sampleSectionTitle');
  const sampleSectionSubtitle = document.querySelector('#sampleSectionSubtitle');
  const previewImage = document.querySelector('#previewImage');
  const previewPlaceholder = document.querySelector('#previewPlaceholder');
  const currentSource = document.querySelector('#currentSource');
  const currentLabel = document.querySelector('#currentLabel');
  const modelStatus = document.querySelector('#modelStatus');
  const runtimeValue = document.querySelector('#runtimeValue');
  const resultLabel = document.querySelector('#resultLabel');
  const resultConfidence = document.querySelector('#resultConfidence');
  const topPredictions = document.querySelector('#topPredictions');
  const runBtn = document.querySelector('#runBtn');
  const randomSampleBtn = document.querySelector('#randomSampleBtn');
  const resetBtn = document.querySelector('#resetBtn');
  const uploadInput = document.querySelector('#uploadInput');

  init();

  function init() {
    if (!state.datasets.length) {
      modelStatus.textContent = '配置缺失';
      setResultState('样例清单未加载', '请先执行 tools/generate_dataset_manifest.py 生成样例清单。');
      return;
    }

    bindEvents();
    renderDatasetTabs();
    switchDataset(state.datasets[0].key);
    warmupModel();
  }

  function bindEvents() {
    randomSampleBtn.addEventListener('click', pickRandomSample);
    runBtn.addEventListener('click', runInference);
    resetBtn.addEventListener('click', resetSelection);
    uploadInput.addEventListener('change', handleUpload);
  }

  function getActiveDataset() {
    return state.datasets.find((dataset) => dataset.key === state.activeDatasetKey) || null;
  }

  function getDatasetByKey(datasetKey) {
    return state.datasets.find((dataset) => dataset.key === datasetKey) || null;
  }

  function renderDatasetTabs() {
    datasetSwitcher.innerHTML = state.datasets.map((dataset) => `
      <button
        type="button"
        class="dataset-tab${dataset.key === state.activeDatasetKey ? ' is-active' : ''}"
        data-dataset-key="${dataset.key}"
      >
        ${dataset.title}
      </button>
    `).join('');

    Array.from(datasetSwitcher.querySelectorAll('.dataset-tab')).forEach((button) => {
      button.addEventListener('click', () => {
        switchDataset(button.dataset.datasetKey);
      });
    });
  }

  function switchDataset(datasetKey) {
    state.activeDatasetKey = datasetKey;
    renderDatasetTabs();
    renderActiveDataset();
    resetSelection();
  }

  function renderActiveDataset() {
    const dataset = getActiveDataset();
    if (!dataset) {
      return;
    }

    sampleSectionTitle.textContent = `${dataset.title} 样例库`;
    sampleSectionSubtitle.textContent = dataset.subtitle;
    sampleGrid.className = `sample-grid sample-grid--${dataset.key}`;
    sampleGrid.removeAttribute('style');
    sampleGrid.innerHTML = dataset.key === 'saracd'
      ? renderSaracdRows(dataset)
      : dataset.samples.map((sample, index) => renderSampleCard(sample, dataset, index)).join('');
    bindSampleCards();
  }

  function renderSaracdRows(dataset) {
    const rows = [];
    for (let index = 0; index < dataset.samples.length; index += 3) {
      const rowSamples = dataset.samples.slice(index, index + 3);
      rows.push(`
        <div class="sample-row">
          ${rowSamples.map((sample, rowIndex) => renderSampleCard(sample, dataset, index + rowIndex)).join('')}
        </div>
      `);
    }
    return rows.join('');
  }

  function renderSampleCard(sample, dataset, index) {
    const source = sample.source || `${dataset.title} · ${sample.label}`;
    const mappedOutputIndex = typeof sample.mappedOutputIndex === 'number' ? sample.mappedOutputIndex : '';
    return `
      <button
        type="button"
        class="sample-card"
        data-dataset-key="${dataset.key}"
        data-label="${sample.label}"
        data-file="${sample.file}"
        data-source="${source}"
        data-mapped-output-index="${mappedOutputIndex}"
        aria-label="${sample.label} 样例"
      >
        <img src="${sample.file}" alt="" aria-hidden="true">
        <div class="sample-card-footer">
          <div>
            <strong>${sample.label}</strong>
            <span>样例 ${String(index + 1).padStart(2, '0')}</span>
          </div>
        </div>
      </button>
    `;
  }

  function bindSampleCards() {
    state.sampleCards = Array.from(sampleGrid.querySelectorAll('.sample-card'));
    state.sampleCards.forEach((card) => {
      card.addEventListener('click', () => {
        selectSample({
          label: card.dataset.label,
          file: card.dataset.file,
          source: card.dataset.source,
          type: 'sample',
          datasetKey: card.dataset.datasetKey,
          mappedOutputIndex: card.dataset.mappedOutputIndex === '' ? null : Number(card.dataset.mappedOutputIndex),
        }, card);
      });
    });
  }

  function selectSample(sample, button) {
    clearActiveCard();
    button.classList.add('is-active');
    state.selectedCard = button;
    updateSelectedImage(sample);
  }

  function pickRandomSample() {
    if (!state.sampleCards.length) {
      return;
    }

    const randomIndex = Math.floor(Math.random() * state.sampleCards.length);
    const card = state.sampleCards[randomIndex];
    if (card) {
      card.click();
      card.scrollIntoView({ behavior: 'smooth', block: 'nearest', inline: 'center' });
    }
  }

  function clearActiveCard() {
    if (state.selectedCard) {
      state.selectedCard.classList.remove('is-active');
    }
  }

  function updateSelectedImage(sample) {
    state.selectedImage = sample;
    previewImage.src = sample.file;
    previewImage.classList.add('is-visible');
    previewPlaceholder.style.display = 'none';
    currentSource.textContent = sample.source || '未选择';
    currentLabel.textContent = sample.label || '未知';
    setResultState('等待运行', '图片已就绪，点击下方“运行分类”查看结果。');
    clearPredictions();
    runtimeValue.textContent = '--';
  }

  function resetSelection() {
    releaseUploadedObjectUrl();
    clearActiveCard();
    state.selectedCard = null;
    state.selectedImage = null;
    previewImage.src = '';
    previewImage.classList.remove('is-visible');
    previewPlaceholder.style.display = 'grid';
    currentSource.textContent = '未选择';
    currentLabel.textContent = '未知';
    setResultState('等待运行', '请选择一张图片后点击“运行分类”。');
    clearPredictions();
    runtimeValue.textContent = '--';
    uploadInput.value = '';
  }

  async function handleUpload(event) {
    const file = event.target.files && event.target.files[0];
    if (!file) {
      return;
    }

    clearActiveCard();
    state.selectedCard = null;
    releaseUploadedObjectUrl();
    const objectUrl = URL.createObjectURL(file);
    state.uploadedObjectUrl = objectUrl;
    const dataset = getActiveDataset();
    updateSelectedImage({
      label: '用户上传',
      file: objectUrl,
      source: `${dataset ? dataset.title : '当前数据集'} · 本地上传 · ${file.name}`,
      type: 'upload',
      datasetKey: dataset ? dataset.key : null,
      mappedOutputIndex: null,
    });
  }

  function loadArrayBuffer(filePath) {
    return new Promise((resolve, reject) => {
      const request = new XMLHttpRequest();
      request.open('GET', filePath, true);
      request.responseType = 'arraybuffer';
      request.onload = () => {
        if ((request.status >= 200 && request.status < 300) || request.status === 0) {
          if (!request.response) {
            reject(new Error(`文件为空或读取失败: ${filePath}`));
            return;
          }
          resolve(new Uint8Array(request.response));
          return;
        }
        reject(new Error(`无法读取文件: ${filePath}`));
      };
      request.onerror = () => reject(new Error(`无法读取文件: ${filePath}`));
      request.send();
    });
  }

  async function warmupModel() {
    if (state.session) {
      modelStatus.textContent = '已加载';
      return;
    }

    if (state.sessionPromise) {
      await state.sessionPromise;
      return;
    }

    state.sessionPromise = (async () => {
      try {
        modelStatus.textContent = '加载中';
        if (window.__ortReady) {
          await window.__ortReady;
        }

        if (!window.ort) {
          throw new Error('ONNX Runtime 未就绪');
        }

        if (!state.modelBytes) {
          state.modelBytes = await loadArrayBuffer(MODEL_PATH);
        }

        state.session = await window.ort.InferenceSession.create(state.modelBytes, {
          executionProviders: ['wasm'],
          graphOptimizationLevel: 'all',
        });
        modelStatus.textContent = '已加载';
      } catch (error) {
        console.error(error);
        showLoadFailure(error);
      } finally {
        state.sessionPromise = null;
      }
    })();

    await state.sessionPromise;
  }

  function releaseUploadedObjectUrl() {
    if (!state.uploadedObjectUrl) {
      return;
    }

    URL.revokeObjectURL(state.uploadedObjectUrl);
    state.uploadedObjectUrl = null;
  }

  function clearPredictions() {
    topPredictions.replaceChildren();
  }

  function setResultState(label, message) {
    resultLabel.textContent = label;
    resultConfidence.textContent = message;
  }

  function getPrimaryOutputTensor(outputs) {
    if (outputs.output) {
      return outputs.output;
    }

    const [firstOutput] = Object.values(outputs);
    if (!firstOutput) {
      throw new Error('模型未返回任何输出');
    }

    return firstOutput;
  }

  async function runInference() {
    if (!state.selectedImage) {
      setResultState('尚未选择图片', '请先从下方样例中选图，或上传自己的图片。');
      return;
    }

    if (!state.session) {
      await warmupModel();
      if (!state.session) {
        return;
      }
    }

    try {
      runBtn.disabled = true;
      runBtn.textContent = '推理中...';

      const imageElement = await loadImageElement(state.selectedImage.file);
      const inputTensor = imageToTensor(imageElement);
      const startedAt = performance.now();
      const outputs = await state.session.run({ input: inputTensor });
      const endedAt = performance.now();
      const outputTensor = getPrimaryOutputTensor(outputs);
      const probabilities = softmax(Array.from(outputTensor.data));
      const ranked = buildRankedPredictions(probabilities);
      renderResults(ranked, endedAt - startedAt);
    } catch (error) {
      console.error(error);
      setResultState('推理失败', '请确认图片格式正确，并重新运行。');
      clearPredictions();
    } finally {
      runBtn.disabled = false;
      runBtn.textContent = '运行分类';
    }
  }

  function buildRankedPredictions(probabilities) {
    const dataset = getDatasetByKey(state.selectedImage?.datasetKey) || getActiveDataset();
    if (!dataset) {
      return FALLBACK_OUTPUT_LABELS.map((label, index) => ({
        label,
        probability: probabilities[index],
      })).sort((left, right) => right.probability - left.probability);
    }

    if (dataset.labelMode === 'direct') {
      return dataset.outputMap.map((item) => ({
        label: item.label,
        probability: probabilities[item.outputIndex],
      })).sort((left, right) => right.probability - left.probability);
    }

    const uniqueEntries = [];
    const usedOutputIndices = new Set();

    if (typeof state.selectedImage?.mappedOutputIndex === 'number') {
      uniqueEntries.push({
        label: state.selectedImage.label,
        probability: probabilities[state.selectedImage.mappedOutputIndex],
      });
      usedOutputIndices.add(state.selectedImage.mappedOutputIndex);
    }

    dataset.outputMap.forEach((item) => {
      if (usedOutputIndices.has(item.outputIndex)) {
        return;
      }
      uniqueEntries.push({
        label: item.label,
        probability: probabilities[item.outputIndex],
      });
      usedOutputIndices.add(item.outputIndex);
    });

    return uniqueEntries.sort((left, right) => right.probability - left.probability);
  }

  function renderResults(ranked, runtime) {
    if (!ranked.length) {
      setResultState('暂无结果', '模型未返回可展示的分类结果。');
      runtimeValue.textContent = `${runtime.toFixed(2)} ms`;
      clearPredictions();
      return;
    }

    const top1 = ranked[0];
    const topPredictionsRanked = ranked.slice(0, TOP_PREDICTIONS_LIMIT);

    setResultState(
      top1.label,
      `预测置信度 ${(top1.probability * 100).toFixed(2)}%，当前推理来自 ${state.selectedImage.source}，下方展示前三类结果。`
    );
    runtimeValue.textContent = `${runtime.toFixed(2)} ms`;
    topPredictions.innerHTML = topPredictionsRanked.map((item, index) => `
      <div>
        <div class="prediction-meta">
          <span>${item.label}</span>
          <strong>${(item.probability * 100).toFixed(2)}%</strong>
        </div>
        <div class="prediction-track">
          <div class="prediction-fill" style="width: ${(item.probability * 100).toFixed(2)}%"></div>
        </div>
      </div>
    `).join('');
  }

  function loadImageElement(src) {
    return new Promise((resolve, reject) => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = reject;
      image.src = src;
    });
  }

  function imageToTensor(image) {
    const canvas = document.createElement('canvas');
    canvas.width = RESIZE_SIZE;
    canvas.height = RESIZE_SIZE;
    const context = canvas.getContext('2d', { willReadFrequently: true });

    if (!context) {
      throw new Error('无法初始化图像预处理上下文');
    }

    const scale = Math.max(RESIZE_SIZE / image.width, RESIZE_SIZE / image.height);
    const drawWidth = image.width * scale;
    const drawHeight = image.height * scale;
    const offsetX = (RESIZE_SIZE - drawWidth) / 2;
    const offsetY = (RESIZE_SIZE - drawHeight) / 2;

    context.fillStyle = '#ffffff';
    context.fillRect(0, 0, RESIZE_SIZE, RESIZE_SIZE);
    context.drawImage(image, offsetX, offsetY, drawWidth, drawHeight);

    const imageData = context.getImageData(8, 8, IMAGE_SIZE, IMAGE_SIZE).data;
    const tensorData = new Float32Array(3 * IMAGE_SIZE * IMAGE_SIZE);

    for (let y = 0; y < IMAGE_SIZE; y += 1) {
      for (let x = 0; x < IMAGE_SIZE; x += 1) {
        const pixelIndex = (y * IMAGE_SIZE + x) * 4;
        const tensorIndex = y * IMAGE_SIZE + x;
        const red = imageData[pixelIndex] / 255;
        const green = imageData[pixelIndex + 1] / 255;
        const blue = imageData[pixelIndex + 2] / 255;

        tensorData[tensorIndex] = (red - MEAN[0]) / STD[0];
        tensorData[IMAGE_SIZE * IMAGE_SIZE + tensorIndex] = (green - MEAN[1]) / STD[1];
        tensorData[2 * IMAGE_SIZE * IMAGE_SIZE + tensorIndex] = (blue - MEAN[2]) / STD[2];
      }
    }

    return new window.ort.Tensor('float32', tensorData, [1, 3, IMAGE_SIZE, IMAGE_SIZE]);
  }

  function softmax(values) {
    const maxValue = Math.max(...values);
    const exps = values.map((value) => Math.exp(value - maxValue));
    const total = exps.reduce((sum, value) => sum + value, 0);
    return exps.map((value) => value / total);
  }

  function showLoadFailure(error) {
    modelStatus.textContent = '加载失败';
    setResultState('模型加载失败', error && error.message ? error.message : '加载失败');
    clearPredictions();
  }
})();
