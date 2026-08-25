document.addEventListener('DOMContentLoaded', () => {
    // DOM Elements
    const dropZone = document.getElementById('drop-zone');
    const dropZoneContent = document.getElementById('drop-zone-content');
    const fileInput = document.getElementById('file-input');
    const btnBrowse = document.getElementById('btn-browse');
    const previewWrapper = document.getElementById('preview-wrapper');
    const imagePreview = document.getElementById('image-preview');
    const btnClearImage = document.getElementById('btn-clear-image');
    
    const sampleCards = document.querySelectorAll('.sample-card');
    const btnGenerate = document.getElementById('btn-generate');
    const modelSelect = document.getElementById('model-select');
    
    const placeholderState = document.getElementById('placeholder-state');
    const loadingState = document.getElementById('loading-state');
    const loaderStatus = document.getElementById('loader-status');
    const progressFill = document.getElementById('progress-fill');
    const resultContent = document.getElementById('result-content');
    
    const captionTextDisplay = document.getElementById('caption-text-display');
    const metaModelName = document.getElementById('meta-model-name');
    const metaLatency = document.getElementById('meta-latency');
    const metaSource = document.getElementById('meta-source');
    const metaResolution = document.getElementById('meta-resolution');
    
    const conceptsTags = document.getElementById('concepts-tags');
    const featureMatrix = document.getElementById('feature-matrix');
    const tokensContainer = document.getElementById('tokens-container');
    
    const btnSpeak = document.getElementById('btn-speak');
    const btnCopy = document.getElementById('btn-copy');
    const btnExportJson = document.getElementById('btn-export-json');

    // State Variables
    let currentImageFile = null;
    let currentBase64Data = null;
    let lastResult = null;

    // --- File & Dropzone Handlers ---
    btnBrowse.addEventListener('click', () => fileInput.click());

    fileInput.addEventListener('change', (e) => {
        if (e.target.files && e.target.files[0]) {
            handleFileSelect(e.target.files[0]);
        }
    });

    ['dragenter', 'dragover'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.add('drag-over');
        });
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropZone.addEventListener(eventName, (e) => {
            e.preventDefault();
            e.stopPropagation();
            dropZone.classList.remove('drag-over');
        });
    });

    dropZone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        if (dt.files && dt.files[0]) {
            handleFileSelect(dt.files[0]);
        }
    });

    btnClearImage.addEventListener('click', (e) => {
        e.stopPropagation();
        resetImageSelection();
    });

    function handleFileSelect(file) {
        if (!file.type.startsWith('image/')) {
            alert('Please select a valid image file (JPG, PNG, WEBP, GIF).');
            return;
        }
        currentImageFile = file;
        currentBase64Data = null;
        
        const reader = new FileReader();
        reader.onload = (e) => {
            imagePreview.src = e.target.result;
            dropZoneContent.classList.add('hidden');
            previewWrapper.classList.remove('hidden');
            btnGenerate.disabled = false;
        };
        reader.readAsDataURL(file);
        clearActiveSamples();
    }

    function resetImageSelection() {
        currentImageFile = null;
        currentBase64Data = null;
        fileInput.value = '';
        imagePreview.src = '';
        previewWrapper.classList.add('hidden');
        dropZoneContent.classList.remove('hidden');
        btnGenerate.disabled = true;
        clearActiveSamples();
    }

    function clearActiveSamples() {
        sampleCards.forEach(c => c.classList.remove('active'));
    }

    // --- Sample Images Generator ---
    sampleCards.forEach(card => {
        card.addEventListener('click', () => {
            clearActiveSamples();
            card.classList.add('active');
            
            const svgElement = card.querySelector('svg');
            if (!svgElement) return;

            // Render SVG sample to canvas -> Base64 JPEG
            const svgString = new XMLSerializer().serializeToString(svgElement);
            const svgBlob = new Blob([svgString], { type: 'image/svg+xml;charset=utf-8' });
            const URL = window.URL || window.webkitURL || window;
            const blobURL = URL.createObjectURL(svgBlob);
            
            const img = new Image();
            img.onload = () => {
                const canvas = document.createElement('canvas');
                canvas.width = 400;
                canvas.height = 240;
                const ctx = canvas.getContext('2d');
                ctx.drawImage(img, 0, 0, 400, 240);
                
                const base64Jpeg = canvas.toDataURL('image/jpeg', 0.9);
                imagePreview.src = base64Jpeg;
                currentBase64Data = base64Jpeg;
                currentImageFile = null;
                
                dropZoneContent.classList.add('hidden');
                previewWrapper.classList.remove('hidden');
                btnGenerate.disabled = false;
            };
            img.src = blobURL;
        });
    });

    // --- Caption Generation Execution ---
    btnGenerate.addEventListener('click', async () => {
        if (!currentImageFile && !currentBase64Data) return;

        // UI Loading State
        placeholderState.classList.add('hidden');
        resultContent.classList.add('hidden');
        loadingState.classList.remove('hidden');
        btnGenerate.disabled = true;

        updateProgress(20, 'Image Preprocessing & Normalization...', 1);

        try {
            const formData = new FormData();
            formData.append('model_id', modelSelect.value);

            let response;
            if (currentImageFile) {
                formData.append('image', currentImageFile);
                response = await fetch('/api/caption', {
                    method: 'POST',
                    body: formData
                });
            } else if (currentBase64Data) {
                response = await fetch('/api/caption', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({
                        model_id: modelSelect.value,
                        image_data: currentBase64Data
                    })
                });
            }

            updateProgress(65, 'Extracting Deep CNN/ViT Feature Embeddings...', 2);
            await new Promise(r => setTimeout(r, 400));

            updateProgress(90, 'Decoding NLP Token Sequence...', 3);
            await new Promise(r => setTimeout(r, 300));

            if (!response.ok) {
                throw new Error(`Server returned HTTP ${response.status}`);
            }

            const data = await response.json();
            lastResult = data;

            updateProgress(100, 'Complete!', 3);
            await new Promise(r => setTimeout(r, 200));

            displayResults(data);

        } catch (err) {
            console.error('Caption Error:', err);
            alert(`Error generating caption: ${err.message}`);
            placeholderState.classList.remove('hidden');
        } finally {
            loadingState.classList.add('hidden');
            btnGenerate.disabled = false;
        }
    });

    function updateProgress(percent, statusText, stepNum) {
        progressFill.style.width = `${percent}%`;
        loaderStatus.innerText = statusText;
        document.querySelectorAll('.pipeline-step').forEach((el, idx) => {
            if (idx + 1 <= stepNum) {
                el.classList.add('active');
            } else {
                el.classList.remove('active');
            }
        });
    }

    // --- Render Results ---
    function displayResults(data) {
        resultContent.classList.remove('hidden');

        // Typewriter effect for caption
        captionTextDisplay.innerText = '';
        const caption = data.caption || 'No caption generated.';
        let charIdx = 0;
        const typeInterval = setInterval(() => {
            if (charIdx < caption.length) {
                captionTextDisplay.innerText += caption.charAt(charIdx);
                charIdx++;
            } else {
                clearInterval(typeInterval);
            }
        }, 20);

        // Metadata
        metaModelName.innerText = data.model_name || data.model_id;
        metaLatency.innerText = `${data.inference_time_ms} ms`;
        metaSource.innerText = data.source || 'Local Pipeline';
        metaResolution.innerText = data.features?.resolution || 'N/A';

        // Concept Tags
        conceptsTags.innerHTML = '';
        if (data.features && data.features.top_concepts) {
            data.features.top_concepts.forEach(c => {
                const tagEl = document.createElement('span');
                tagEl.className = 'tag-pill';
                tagEl.innerHTML = `${c.tag} <span class="tag-score">${Math.round(c.confidence * 100)}%</span>`;
                conceptsTags.appendChild(tagEl);
            });
        }

        // ResNet Feature Vector Matrix
        featureMatrix.innerHTML = '';
        const vector = data.features?.resnet_vector_64 || [];
        vector.slice(0, 32).forEach(val => {
            const bar = document.createElement('div');
            bar.className = 'feature-bar';
            bar.style.height = `${Math.max(10, Math.round(val * 100))}%`;
            bar.title = `Feature Activation: ${val}`;
            featureMatrix.appendChild(bar);
        });

        // Tokens Breakdown
        tokensContainer.innerHTML = '';
        if (data.tokens) {
            data.tokens.forEach(tok => {
                const pill = document.createElement('div');
                pill.className = 'token-pill';
                pill.innerHTML = `<span>${tok.token}</span><span class="token-score">${Math.round(tok.score * 100)}%</span>`;
                tokensContainer.appendChild(pill);
            });
        }
    }

    // --- Action Button Listeners ---
    btnSpeak.addEventListener('click', () => {
        if (!captionTextDisplay.innerText) return;
        if ('speechSynthesis' in window) {
            window.speechSynthesis.cancel(); // Stop ongoing speech
            const utterance = new SpeechSynthesisUtterance(captionTextDisplay.innerText);
            utterance.rate = 1.0;
            utterance.pitch = 1.0;
            window.speechSynthesis.speak(utterance);
        } else {
            alert('Text-to-speech is not supported by your browser.');
        }
    });

    btnCopy.addEventListener('click', () => {
        if (!captionTextDisplay.innerText) return;
        navigator.clipboard.writeText(captionTextDisplay.innerText).then(() => {
            btnCopy.innerHTML = '<i class="fa-solid fa-check"></i> Copied!';
            setTimeout(() => {
                btnCopy.innerHTML = '<i class="fa-regular fa-copy"></i> Copy';
            }, 2000);
        });
    });

    btnExportJson.addEventListener('click', () => {
        if (!lastResult) return;
        const jsonStr = JSON.stringify(lastResult, null, 2);
        const blob = new Blob([jsonStr], { type: 'application/json' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `caption_analysis_${Date.now()}.json`;
        a.click();
        URL.revokeObjectURL(url);
    });
});
