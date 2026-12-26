


// GLOBALS

    const API_BASE = window.GEOSAT_API_BASE || 'http://127.0.0.1:5000';
    const MAX_UPLOAD_BYTES = 25 * 1024 * 1024;
    const MAX_BATCH_SELECT = 16;
    let currentResults = [];           // array of result objects from API
    let visibleResults = [];           // filtered/sorted subset shown in grid & viewer
    let batchResults = [];             // grouped batch retrieval items
    let selectedBatchFiles = new Set();
    let selectedResultIndex = -1;      // index inside visibleResults
    let selectedResult = null;         // for viewer
    let compareSarActive = false;      // side-by-side SAR compare state
    let selectedFile = null;           // File object for upload
    let selectedArchiveFile = null;    // Archive filename
    let selectedArchiveKind = 'sar';   // Modality of selectedArchiveFile
    let lastQueryDirection = 'sar_to_optical';
    let currentQueryPreviewUrl = '';   // Data/Object/API URL for active query
    let currentQueryPreviewName = '';  // Name of active query
    let queryLog = [];

    // ============================================================
                          // DOM refs
    
    const fileInput = document.getElementById('fileInput');
    const uploadArea = document.getElementById('uploadArea');
    const browseLink = document.getElementById('browseLink');
    const fileInfo = document.getElementById('fileInfo');
    const fileName = document.getElementById('fileName');
    const clearFileBtn = document.getElementById('clearFileBtn');
    const archiveBrowser = document.getElementById('archiveBrowser');
    const archiveGrid = document.getElementById('archiveGrid');
    const refreshArchiveBtn = document.getElementById('refreshArchiveBtn');
    const batchPanel = document.getElementById('batchPanel');
    const batchTileGrid = document.getElementById('batchTileGrid');
    const batchSelectedCount = document.getElementById('batchSelectedCount');
    const batchSelectSampleBtn = document.getElementById('batchSelectSampleBtn');
    const batchClearBtn = document.getElementById('batchClearBtn');
    const batchRefreshBtn = document.getElementById('batchRefreshBtn');
    const runBatchBtn = document.getElementById('runBatchBtn');
    const batchResultsSection = document.getElementById('batchResultsSection');
    const queryPreviewCard = document.getElementById('queryPreviewCard');
    const queryPreviewImg = document.getElementById('queryPreviewImg');
    const queryPreviewLabel = document.getElementById('queryPreviewLabel');
    const clearQueryPreviewBtn = document.getElementById('clearQueryPreviewBtn');
    const inspectQueryEmbeddingBtn = document.getElementById('inspectQueryEmbeddingBtn');
    const queryEmbeddingBox = document.getElementById('queryEmbeddingBox');
    const queryPreviewBadge = document.getElementById('queryPreviewBadge');
    const uploadHint = document.getElementById('uploadHint');
    const archiveTabLabel = document.getElementById('archiveTabLabel');
    const archiveSubtitle = document.getElementById('archiveSubtitle');
    const directionSelect = document.getElementById('directionSelect');
    const topKSelect = document.getElementById('topKSelect');
    const minScoreRange = document.getElementById('minScoreRange');
    const minScoreVal = document.getElementById('minScoreVal');
    const ttaCheckbox = document.getElementById('ttaCheckbox');
    const rerankCheckbox = document.getElementById('rerankCheckbox');
    const resetParamsBtn = document.getElementById('resetParamsBtn');
    const searchBtn = document.getElementById('searchBtn');
    const searchStatus = document.getElementById('search-status');
    const statusLines = {
        s1: document.getElementById('s1'),
        s2: document.getElementById('s2'),
        s3: document.getElementById('s3')
    };

    const cardGrid = document.getElementById('card-grid');
    const resultsQueryLabel = document.getElementById('resultsQueryLabel');
    const resultsTitle = document.getElementById('resultsTitle');
    const resultsMeta = document.getElementById('resultsMeta');
    const resultsFilterInput = document.getElementById('resultsFilterInput');
    const resultsSortSelect = document.getElementById('resultsSortSelect');
    const toggleLayoutBtn = document.getElementById('toggleLayoutBtn');
    const exportCsvBtn = document.getElementById('exportCsvBtn');
    const exportJsonBtn = document.getElementById('exportJsonBtn');

    // Viewer elements

    const vwImage = document.getElementById('vw-image');
    const vwThumb = document.getElementById('vw-thumb');
    const viewerStage = document.getElementById('viewerStage');
    const vwComparePane = document.getElementById('vw-compare-pane');
    const vwCompareBadge = document.getElementById('vw-compare-badge');
    const vwSarImage = document.getElementById('vw-sar-image');
    const vwSarLabel = document.getElementById('vw-sar-label');
    const compareToggleBtn = document.getElementById('compareToggleBtn');
    const prevResultBtn = document.getElementById('prevResultBtn');
    const nextResultBtn = document.getElementById('nextResultBtn');
    const viewerIndexPill = document.getElementById('viewerIndexPill');
    const vwSensorBadge = document.getElementById('vw-sensor-badge');
    const vwDateBadge = document.getElementById('vw-date-badge');
    const vwTitle = document.getElementById('vw-title');
    const vwScoreBar = document.getElementById('vw-score-bar');
    const vwScoreVal = document.getElementById('vw-score-val');
    const mdSensor = document.getElementById('md-sensor');
    const mdDate = document.getElementById('md-date');
    const mdCoords = document.getElementById('md-coords');
    const mdCloud = document.getElementById('md-cloud');
    const mdCosine = document.getElementById('md-cosine');
    const mdRank = document.getElementById('md-rank');
    const mdRes = document.getElementById('md-res');
    const downloadBtn = document.getElementById('downloadBtn');
    const findSimilarBtn = document.getElementById('findSimilarBtn');
    const inspectEmbeddingBtn = document.getElementById('inspectEmbeddingBtn');
    const viewerEmbeddingBox = document.getElementById('viewerEmbeddingBox');

    // Dashboard

    const dashIndexed = document.getElementById('dashIndexed');
    const dashSarCount = document.getElementById('dashSarCount');
    const dashIndexStatus = document.getElementById('dashIndexStatus');
    const dashMemoryHint = document.getElementById('dashMemoryHint');
    const dashEncoder = document.getElementById('dashEncoder');
    const dashParamsHint = document.getElementById('dashParamsHint');
    const dashQueryTime = document.getElementById('dashQueryTime');
    const dashUptimeHint = document.getElementById('dashUptimeHint');
    const dashDim = document.getElementById('dashDim');
    const dashPercentiles = document.getElementById('dashPercentiles');
    const dashQueryCounts = document.getElementById('dashQueryCounts');
    const dashRateLimit = document.getElementById('dashRateLimit');
    const dashFrameworkDevice = document.getElementById('dashFrameworkDevice');
    const dashBatch = document.getElementById('dashBatch');
    const dashEvalRecall = document.getElementById('dashEvalRecall');
    const dashEvalMrr = document.getElementById('dashEvalMrr');
    const dashRefreshBtn = document.getElementById('dashRefreshBtn');
    const warmupCacheBtn = document.getElementById('warmupCacheBtn');
    const invalidateCacheBtn = document.getElementById('invalidateCacheBtn');
    const dashActionStatus = document.getElementById('dashActionStatus');

    // ============================================================
                            // Navigation

    function navigateTo(pageId) {
        document.querySelectorAll('.nav-btn').forEach(b => b.classList.remove('active'));
        document.querySelector(`.nav-btn[data-page="${pageId}"]`)?.classList.add('active');

        document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
        document.getElementById('page-' + pageId).classList.add('active');

        if (pageId === 'results') {
            // animate score bars if present
            setTimeout(animateScores, 100);
        }
        if (pageId === 'dash') {
            fetchDashboardStatus();
        }
    }

    document.querySelectorAll('.nav-btn').forEach(btn => {
        btn.addEventListener('click', function() {
            navigateTo(this.dataset.page);
        });
    });

    // ============================================================
                      // File Upload Handle

    browseLink.addEventListener('click', (e) => {
        e.stopPropagation();
        fileInput.click();
    });

    uploadArea.addEventListener('click', () => {
        fileInput.click();
    });

    fileInput.addEventListener('change', (e) => {
        const file = e.target.files[0];
        if (file) {
            selectFile(file);
        } else {
            clearFileSelection();
        }
    });

    uploadArea.addEventListener('dragover', (event) => {
        event.preventDefault();
        uploadArea.classList.add('is-dragging');
    });

    uploadArea.addEventListener('dragleave', () => {
        uploadArea.classList.remove('is-dragging');
    });

    uploadArea.addEventListener('drop', (event) => {
        event.preventDefault();
        uploadArea.classList.remove('is-dragging');
        selectFile(event.dataTransfer.files[0]);
    });

    function selectFile(file) {
        if (!file) return;
        if (!file.type.startsWith('image/')) {
            showSearchError('Please choose an image file.');
            return;
        }
        if (file.size > MAX_UPLOAD_BYTES) {
            showSearchError('Please choose an image smaller than 25 MB.');
            return;
        }
        if (currentQueryPreviewUrl.startsWith('blob:')) {
            URL.revokeObjectURL(currentQueryPreviewUrl);
        }
        selectedFile = file;
        selectedArchiveFile = null;
        document.querySelectorAll('.archive-item.selected').forEach(el => el.classList.remove('selected'));

        currentQueryPreviewUrl = URL.createObjectURL(file);
        currentQueryPreviewName = file.name;
        fileName.textContent = file.name;
        fileInfo.style.display = 'block';
        searchStatus.style.display = 'none';
        updateQueryPreview();
    }

    function getDirection() {
        return directionSelect?.value === 'optical_to_sar' ? 'optical_to_sar' : 'sar_to_optical';
    }

    function getQueryKind(direction = getDirection()) {
        return direction === 'optical_to_sar' ? 'optical' : 'sar';
    }

    function getTargetKind(direction = getDirection()) {
        return direction === 'optical_to_sar' ? 'sar' : 'optical';
    }

    function formatDirectionLabel(direction) {
        return direction === 'optical_to_sar' ? 'Optical → SAR' : 'SAR → Optical';
    }

    function syncDirectionUI() {
        const direction = getDirection();
        const isOptToSar = direction === 'optical_to_sar';
        const qModality = isOptToSar ? 'OPTICAL' : 'SAR';
        const tModality = isOptToSar ? 'SAR' : 'Optical';

        if (uploadHint) {
            uploadHint.textContent = `Enables ${formatDirectionLabel(direction)} cross-modal similarity search`;
        }
        if (archiveTabLabel) {
            archiveTabLabel.textContent = `${isOptToSar ? 'Optical' : 'SAR'} archive`;
        }
        if (archiveSubtitle) {
            archiveSubtitle.innerHTML = `<i class="ti ti-radar-2" aria-hidden="true"></i> Click any ${isOptToSar ? 'Optical' : 'SAR'} tile to match ${tModality}`;
        }
        if (queryPreviewBadge) {
            queryPreviewBadge.textContent = `ACTIVE ${qModality} QUERY`;
        }
    }

    function selectArchiveSample(filename, itemEl) {
        if (currentQueryPreviewUrl.startsWith('blob:')) {
            URL.revokeObjectURL(currentQueryPreviewUrl);
        }
        const kind = getQueryKind();
        selectedFile = null;
        fileInput.value = '';
        fileInfo.style.display = 'none';
        fileName.textContent = '';

        selectedArchiveFile = filename;
        selectedArchiveKind = kind;
        document.querySelectorAll('.archive-item.selected').forEach(el => el.classList.remove('selected'));
        itemEl?.classList.add('selected');

        currentQueryPreviewUrl = `${API_BASE}/api/image/${kind}/${encodeURIComponent(filename)}`;
        currentQueryPreviewName = filename;
        searchStatus.style.display = 'none';
        syncDirectionUI();
        updateQueryPreview();
    }

    function updateQueryPreview() {
        if (!queryPreviewCard) return;
        if (currentQueryPreviewUrl && currentQueryPreviewName) {
            queryPreviewImg.src = currentQueryPreviewUrl;
            queryPreviewLabel.textContent = currentQueryPreviewName;
            queryPreviewCard.style.display = 'flex';
        } else {
            queryPreviewCard.style.display = 'none';
            queryPreviewImg.src = 'images/placeholder.svg';
            queryPreviewLabel.textContent = '—';
        }
        if (queryEmbeddingBox) {
            queryEmbeddingBox.style.display = 'none';
            queryEmbeddingBox.innerHTML = '';
        }
    }

    clearFileBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        clearFileSelection();
    });

    clearQueryPreviewBtn?.addEventListener('click', clearFileSelection);

    function clearFileSelection() {
        if (currentQueryPreviewUrl.startsWith('blob:')) {
            URL.revokeObjectURL(currentQueryPreviewUrl);
        }
        selectedFile = null;
        selectedArchiveFile = null;
        currentQueryPreviewUrl = '';
        currentQueryPreviewName = '';
        fileInput.value = '';
        fileInfo.style.display = 'none';
        fileName.textContent = '';
        document.querySelectorAll('.archive-item.selected').forEach(el => el.classList.remove('selected'));
        updateQueryPreview();
    }

    async function loadArchiveSamples() {
        if (!archiveGrid) return;
        const kind = getQueryKind();
        const label = kind === 'optical' ? 'Optical' : 'SAR';
        archiveGrid.innerHTML = `<div class="archive-loading">Loading ${label} samples...</div>`;
        try {
            const resp = await fetch(`${API_BASE}/api/images/${kind}?limit=24`);
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const data = await resp.json();
            const files = data.files || [];
            if (!files.length) {
                archiveGrid.innerHTML = `<div class="archive-loading">No ${label} images found in backend archive.</div>`;
                return;
            }
            archiveGrid.innerHTML = '';
            files.forEach(fname => {
                const card = document.createElement('button');
                card.type = 'button';
                card.className = 'archive-item';
                if (selectedArchiveFile === fname && selectedArchiveKind === kind) card.classList.add('selected');
                const safeSrc = sanitizeImageUrl(`/api/image/${kind}/${fname}`) || 'images/placeholder.svg';
                card.innerHTML = `
                    <img src="${safeSrc}" alt="${escapeHtml(fname)}" loading="lazy" />
                    <div class="archive-item-label" title="${escapeHtml(fname)}">${escapeHtml(fname)}</div>
                `;
                card.addEventListener('click', () => selectArchiveSample(fname, card));
                archiveGrid.appendChild(card);
            });
        } catch (err) {
            archiveGrid.innerHTML = `<div class="archive-loading">Failed to load ${label} archive: ${escapeHtml(err.message)}</div>`;
        }
    }

    directionSelect?.addEventListener('change', () => {
        const expectedKind = getQueryKind();
        if (selectedArchiveFile && selectedArchiveKind !== expectedKind) {
            clearFileSelection();
        }
        selectedBatchFiles.clear();
        updateBatchControls();
        syncDirectionUI();
        if (archiveBrowser && archiveBrowser.style.display !== 'none') {
            loadArchiveSamples();
        }
        if (batchPanel && batchPanel.style.display !== 'none') {
            loadBatchTiles();
        }
    });

    function updateBatchControls() {
        const n = selectedBatchFiles.size;
        if (batchSelectedCount) batchSelectedCount.textContent = `${n} selected`;
        if (runBatchBtn) {
            runBatchBtn.disabled = n === 0;
            runBatchBtn.innerHTML = `<i class="ti ti-player-play" aria-hidden="true"></i> Run batch retrieval (${n} selected)`;
        }
    }

    async function loadBatchTiles() {
        if (!batchTileGrid) return;
        const kind = getQueryKind();
        const label = kind === 'optical' ? 'Optical' : 'SAR';
        batchTileGrid.innerHTML = `<div class="archive-loading">Loading ${label} tiles...</div>`;
        try {
            const resp = await fetch(`${API_BASE}/api/images/${kind}?limit=24`);
            if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
            const data = await resp.json();
            const files = data.files || [];
            if (!files.length) {
                batchTileGrid.innerHTML = `<div class="archive-loading">No ${label} tiles available.</div>`;
                return;
            }
            batchTileGrid.innerHTML = '';
            files.forEach(fname => {
                const card = document.createElement('button');
                card.type = 'button';
                card.className = 'archive-item';
                card.dataset.filename = fname;
                if (selectedBatchFiles.has(fname)) card.classList.add('selected');
                const safeSrc = sanitizeImageUrl(`/api/image/${kind}/${fname}`) || 'images/placeholder.svg';
                card.innerHTML = `
                    <img src="${safeSrc}" alt="${escapeHtml(fname)}" loading="lazy" />
                    <div class="archive-item-label" title="${escapeHtml(fname)}">${escapeHtml(fname)}</div>
                `;
                card.addEventListener('click', () => {
                    if (selectedBatchFiles.has(fname)) {
                        selectedBatchFiles.delete(fname);
                        card.classList.remove('selected');
                    } else {
                        if (selectedBatchFiles.size >= MAX_BATCH_SELECT) {
                            showToast(`Batch limit is ${MAX_BATCH_SELECT} images.`, 'info');
                            return;
                        }
                        selectedBatchFiles.add(fname);
                        card.classList.add('selected');
                    }
                    updateBatchControls();
                });
                batchTileGrid.appendChild(card);
            });
        } catch (err) {
            batchTileGrid.innerHTML = `<div class="archive-loading">Failed to load tiles: ${escapeHtml(err.message)}</div>`;
        }
    }

    batchRefreshBtn?.addEventListener('click', loadBatchTiles);
    batchClearBtn?.addEventListener('click', () => {
        selectedBatchFiles.clear();
        batchTileGrid?.querySelectorAll('.archive-item.selected').forEach(el => el.classList.remove('selected'));
        updateBatchControls();
    });
    batchSelectSampleBtn?.addEventListener('click', () => {
        const items = Array.from(batchTileGrid?.querySelectorAll('.archive-item') || []).slice(0, 4);
        selectedBatchFiles.clear();
        batchTileGrid?.querySelectorAll('.archive-item.selected').forEach(el => el.classList.remove('selected'));
        items.forEach(el => {
            const fname = el.dataset.filename;
            if (fname) {
                selectedBatchFiles.add(fname);
                el.classList.add('selected');
            }
        });
        updateBatchControls();
    });

    async function doBatchSearch() {
        if (selectedBatchFiles.size === 0) {
            showSearchError('Select at least one tile in Batch workbench.');
            return;
        }
        const direction = getDirection();
        const kVal = parseInt(topKSelect ? topKSelect.value : '6', 10);
        const minScorePct = minScoreRange ? parseInt(minScoreRange.value, 10) : 0;
        const ttaEnabled = Boolean(ttaCheckbox && ttaCheckbox.checked);

        if (runBatchBtn) {
            runBatchBtn.disabled = true;
            runBatchBtn.innerHTML = '<i class="ti ti-loader" aria-hidden="true"></i> Running batch...';
        }
        searchStatus.style.display = 'block';
        searchStatus.classList.remove('error');
        statusLines.s1.textContent = `▶ Encoding ${selectedBatchFiles.size} batch queries...`;
        statusLines.s2.textContent = '▶ Executing vectorized similarity search...';
        statusLines.s3.textContent = '▶ Grouping top matches...';

        try {
            const payload = {
                queries: Array.from(selectedBatchFiles),
                k: kVal,
                limit: 2000,
                direction,
                tta: ttaEnabled,
            };
            if (minScorePct > 0) payload.min_score = Number((minScorePct / 100).toFixed(2));

            const resp = await fetch(`${API_BASE}/api/retrieve/batch`, {
                method: 'POST',
                headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
                body: JSON.stringify(payload),
            });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);

            lastQueryDirection = data.direction || direction;
            batchResults = data.results || [];
            currentResults = batchResults.flatMap(g => g.results || []);
            queryLog.unshift({
                t: new Date().toLocaleTimeString(),
                q: `[Batch: ${batchResults.length} tiles]`,
                r: currentResults.length,
                ms: data.latency_ms || 0,
            });
            queryLog = queryLog.slice(0, 6);
            renderLog();
            renderBatchResults(data);
            searchStatus.style.display = 'none';
            navigateTo('results');
            showToast(`Batch search completed (${batchResults.length} queries in ${data.latency_ms}ms).`, 'success');
        } catch (err) {
            showSearchError(err.message);
        } finally {
            updateBatchControls();
        }
    }

    runBatchBtn?.addEventListener('click', doBatchSearch);

    refreshArchiveBtn?.addEventListener('click', loadArchiveSamples);
    minScoreRange?.addEventListener('input', () => {
        if (minScoreVal) minScoreVal.textContent = `${minScoreRange.value}%`;
    });

    function escapeHtml(value) {
        return String(value)
            .replaceAll('&', '&amp;')
            .replaceAll('<', '&lt;')
            .replaceAll('>', '&gt;')
            .replaceAll('"', '&quot;')
            .replaceAll("'", '&#039;');
    }

    function sanitizeImageUrl(rawUrl) {
        if (!rawUrl || typeof rawUrl !== 'string') return '';
        const trimmed = rawUrl.trim();
        // Allow relative endpoints hosted on our backend API
        if (trimmed.startsWith('/') && !trimmed.startsWith('//')) {
            return `${API_BASE}${encodeURI(trimmed)}`;
        }
        // Validate explicit web schemes to prevent javascript: / data: / vbscript: DOM XSS
        try {
            const parsed = new URL(trimmed);
            if (parsed.protocol === 'http:' || parsed.protocol === 'https:') {
                return parsed.href;
            }
        } catch {
            return '';
        }
        return '';
    }

    function showSearchError(message) {
        searchStatus.style.display = 'block';
        searchStatus.classList.add('error');
        statusLines.s1.textContent = `❌ ${message}`;
        statusLines.s2.textContent = '';
        statusLines.s3.textContent = '';
    }

    // ============================================================
                        // Search (doSearch)

    async function doSearch() {
        if (!selectedFile && !selectedArchiveFile) {
            showSearchError('Please upload an image or pick a tile from the archive browser.');
            return;
        }

        const direction = getDirection();

        // Show status
        searchStatus.style.display = 'block';
        searchStatus.classList.remove('error');
        const statusMsg = ['▶ Encoding query vector...', '▶ Searching database...', '▶ Ranking by cosine similarity...'];
        ['s1','s2','s3'].forEach((id, i) => {
            document.getElementById(id).textContent = statusMsg[i];
            document.getElementById(id).style.color = 'var(--color-text-secondary)';
        });

        // Disable search button
        searchBtn.disabled = true;
        searchBtn.innerHTML = '<i class="ti ti-loader"></i> Searching...';

        try {
            const kVal = topKSelect ? topKSelect.value : '6';
            const minScorePct = minScoreRange ? parseInt(minScoreRange.value, 10) : 0;
            const ttaEnabled = Boolean(ttaCheckbox && ttaCheckbox.checked);
            const rerankEnabled = Boolean(rerankCheckbox && rerankCheckbox.checked);

            const controller = new AbortController();
            const timeout = setTimeout(() => controller.abort(), 120000);
            let fetchOptions;

            if (selectedFile) {
                const formData = new FormData();
                formData.append('file', selectedFile);
                formData.append('k', kVal);
                formData.append('limit', '2000');
                formData.append('refresh_cache', 'false');
                formData.append('tta', String(ttaEnabled));
                formData.append('rerank', String(rerankEnabled));
                formData.append('direction', direction);
                if (minScorePct > 0) {
                    formData.append('min_score', (minScorePct / 100).toFixed(2));
                }
                fetchOptions = {
                    method: 'POST',
                    headers: getAuthHeaders(),
                    body: formData,
                    signal: controller.signal,
                };
            } else {
                const payload = {
                    query_file: selectedArchiveFile,
                    k: parseInt(kVal, 10),
                    limit: 2000,
                    refresh_cache: false,
                    tta: ttaEnabled,
                    rerank: rerankEnabled,
                    direction,
                };
                if (minScorePct > 0) {
                    payload.min_score = Number((minScorePct / 100).toFixed(2));
                }
                fetchOptions = {
                    method: 'POST',
                    headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
                    body: JSON.stringify(payload),
                    signal: controller.signal,
                };
            }

            const response = await fetch(`${API_BASE}/api/retrieve`, fetchOptions);
            clearTimeout(timeout);

            if (!response.ok) {
                const errData = await response.json().catch(() => ({}));
                throw new Error(errData.error || `HTTP ${response.status}`);
            }

            const data = await response.json();
            lastQueryDirection = data.direction || direction;
            // data = { query, direction, count, results: [ { rank, filename, score, match_percent, image_url }, ... ] }
            currentResults = data.results || [];
            queryLog.unshift({
                t: new Date().toLocaleTimeString(),
                q: data.query || '[Image query]',
                r: data.count || 0,
                ms: data.latency_ms || 0
            });
            queryLog = queryLog.slice(0, 6);
            renderLog();

            // Update status with success
            document.getElementById('s1').textContent = '✓ Query encoded';
            document.getElementById('s2').textContent = '✓ Database searched';
            document.getElementById('s3').textContent = `✓ Found ${data.count} results`;

            // Hide status after a moment
            setTimeout(() => {
                searchStatus.style.display = 'none';
            }, 1200);

            // Render results
            renderResults(data);

            // Navigate to results page
            navigateTo('results');

        } catch (err) {
            console.error(err);
            const message = err.name === 'AbortError'
                ? 'Request timed out. Please try again.'
                : err.message;
            searchStatus.classList.add('error');
            document.getElementById('s1').textContent = '❌ Error: ' + message;
            document.getElementById('s2').textContent = '';
            document.getElementById('s3').textContent = 'Please check console and backend.';
        } finally {
            searchBtn.disabled = false;
            searchBtn.innerHTML = '<i class="ti ti-search" aria-hidden="true"></i> Search satellite archive';
        }
    }

    // ============================================================
                          // Render Results
 
    function getFilteredSortedResults() {
        const term = (resultsFilterInput?.value || '').trim().toLowerCase();
        const sortBy = resultsSortSelect?.value || 'score-desc';
        let list = currentResults.filter(item =>
            !term || (item.filename || '').toLowerCase().includes(term)
        );
        if (sortBy === 'score-asc') {
            list.sort((a, b) => (a.score || 0) - (b.score || 0));
        } else if (sortBy === 'name-asc') {
            list.sort((a, b) => (a.filename || '').localeCompare(b.filename || ''));
        } else {
            list.sort((a, b) => (b.score || 0) - (a.score || 0));
        }
        return list;
    }

    function drawResultCards() {
        visibleResults = getFilteredSortedResults();
        if (visibleResults.length === 0) {
            cardGrid.innerHTML = `<div class="result-card" style="grid-column:1/-1;padding:30px;text-align:center;color:var(--color-text-tertiary);">No matching results found.</div>`;
            return;
        }

        let html = '';
        visibleResults.forEach((res, index) => {
            const score = res.match_percent || 0;
            const filename = escapeHtml(res.filename || 'unknown');
            const safeUrl = sanitizeImageUrl(res.image_url);
            const imageUrl = safeUrl || 'images/placeholder.svg';
            const sensor = lastQueryDirection === 'optical_to_sar' ? 'SAR' : 'Optical';
            const date = filename.match(/\d{4}-\d{2}-\d{2}/) ? filename.match(/\d{4}-\d{2}-\d{2}/)[0] : '2024-01-01';
            const cloud = '—';
            const resStr = '10m';
            const tags = ['SAR', 'Optical'];

            html += `
                <div class="result-card" data-index="${index}" onclick="viewResult(${index})">
                    <div class="result-thumb" style="background:var(--color-background-info);">
                        <span class="result-badge sensor">#${res.rank || index + 1} · ${sensor}</span>
                        <span class="result-badge cloud">☁ ${cloud}</span>
                        <i class="ti ti-crosshair result-icon" aria-hidden="true"></i>
                        <img src="${imageUrl}" style="width:100%;height:100%;object-fit:cover;position:absolute;top:0;left:0;opacity:0.85;" alt="${filename}" onerror="this.src='images/placeholder.svg'; this.style.opacity='0.4';" />
                    </div>
                    <div class="result-body">
                        <div class="result-title">${filename}</div>
                        <div class="result-date">${date}</div>
                        <div class="result-tags">
                            ${tags.map(t => `<span class="tag">${t}</span>`).join('')}
                            <span class="tag res">${resStr}</span>
                        </div>
                        <div class="result-score-row">
                            <span class="result-score-label">Match</span>
                            <span class="result-score-value" style="color:${scoreColor(score)}">${score}%</span>
                        </div>
                        <div class="result-score-bar">
                            <div class="score-bar" data-score="${score}" style="width:0%;background:${scoreColor(score)};transition:width 0.5s ease ${index * 60}ms;"></div>
                        </div>
                    </div>
                </div>
            `;
        });
        cardGrid.innerHTML = html;
        setTimeout(animateScores, 50);
    }

    function renderBatchResults(data) {
        if (!batchResultsSection || !cardGrid) return;
        const groups = data.results || [];
        const direction = data.direction || lastQueryDirection;
        const qKind = getQueryKind(direction);
        resultsQueryLabel.textContent = `Batch · ${groups.length} tile${groups.length !== 1 ? 's' : ''}`;
        const totalMatches = groups.reduce((acc, g) => acc + (g.results?.length || 0), 0);
        resultsTitle.textContent = `${totalMatches} batch matches across ${groups.length} queries`;
        const timeStr = data.latency_ms ? `${(data.latency_ms / 1000).toFixed(2)} s` : '—';
        resultsMeta.textContent = `Retrieved in ${timeStr} · ${formatDirectionLabel(direction)}${data.tta ? ' · TTA on' : ''}`;

        cardGrid.style.display = 'none';
        batchResultsSection.style.display = 'flex';
        batchResultsSection.innerHTML = '';

        groups.forEach((group, gIdx) => {
            const groupCard = document.createElement('div');
            groupCard.className = 'batch-group-card';
            const qImgUrl = sanitizeImageUrl(`/api/image/${qKind}/${group.query}`) || 'images/placeholder.svg';
            const matches = group.results || [];
            groupCard.innerHTML = `
                <div class="batch-group-header">
                    <div class="batch-group-query">
                        <img src="${qImgUrl}" alt="${escapeHtml(group.query)}" />
                        <div>
                            <div class="batch-group-title">${escapeHtml(group.query)}</div>
                            <div class="stat-hint">${matches.length} match${matches.length !== 1 ? 'es' : ''}</div>
                        </div>
                    </div>
                </div>
                <div class="batch-mini-grid"></div>
            `;
            const miniGrid = groupCard.querySelector('.batch-mini-grid');
            matches.forEach((res, mIdx) => {
                const btn = document.createElement('button');
                btn.type = 'button';
                btn.className = 'batch-mini-card';
                const safeUrl = sanitizeImageUrl(res.image_url) || 'images/placeholder.svg';
                const pct = res.match_percent || 0;
                btn.innerHTML = `
                    <img src="${safeUrl}" alt="${escapeHtml(res.filename)}" loading="lazy" />
                    <div class="batch-mini-body">
                        <div class="batch-mini-name" title="${escapeHtml(res.filename)}">#${res.rank || mIdx + 1} ${escapeHtml(res.filename)}</div>
                        <div class="batch-mini-score" style="color:${scoreColor(pct)}">${pct}% · ${Number(res.score || 0).toFixed(3)}</div>
                    </div>
                `;
                btn.addEventListener('click', () => {
                    currentQueryPreviewUrl = `${API_BASE}/api/image/${qKind}/${encodeURIComponent(group.query)}`;
                    currentQueryPreviewName = group.query;
                    visibleResults = matches;
                    viewResult(mIdx);
                });
                miniGrid.appendChild(btn);
            });
            batchResultsSection.appendChild(groupCard);
        });
    }

    function renderResults(data) {
        if (batchResultsSection) batchResultsSection.style.display = 'none';
        if (cardGrid) cardGrid.style.display = '';
        const query = data.query || 'uploaded image';
        const count = data.count || 0;
        const direction = data.direction || lastQueryDirection;
        const tags = [formatDirectionLabel(direction)];
        if (data.tta) tags.push('TTA on');
        if (data.rerank) tags.push('Rerank on');
        if (data.cache_hit) tags.push('LRU cache hit');
        resultsQueryLabel.textContent = `Query · "${query}"`;
        resultsTitle.textContent = `${count} result${count !== 1 ? 's' : ''} found`;

        const timeStr = data.latency_ms ? `${(data.latency_ms / 1000).toFixed(2)} s` : '—';
        resultsMeta.textContent = `Retrieved in ${timeStr} · ${tags.join(' · ')}`;
        if (resultsFilterInput) resultsFilterInput.value = '';
        drawResultCards();
    }

    resultsFilterInput?.addEventListener('input', drawResultCards);
    resultsSortSelect?.addEventListener('change', drawResultCards);
    toggleLayoutBtn?.addEventListener('click', () => {
        cardGrid.classList.toggle('list-view');
        toggleLayoutBtn.classList.toggle('active-toggle');
    });

    function sanitizeCsvCell(val) {
        const str = String(val ?? '');
        const safe = /^[=+\-@\t\r]/.test(str) ? `'${str}` : str;
        return `"${safe.replaceAll('"', '""')}"`;
    }

    function triggerDownloadBlob(filename, content, mimeType) {
        const blob = new Blob([content], { type: mimeType });
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a');
        link.href = url;
        link.download = filename;
        document.body.appendChild(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    function collectExportRows() {
        if (batchResultsSection && batchResultsSection.style.display !== 'none' && batchResults.length > 0) {
            const rows = [];
            batchResults.forEach(group => {
                (group.results || []).forEach((r, idx) => {
                    rows.push({
                        query: group.query,
                        direction: lastQueryDirection,
                        rank: r.rank || idx + 1,
                        filename: r.filename,
                        score: r.score,
                        match_percent: r.match_percent,
                        image_url: r.image_url,
                    });
                });
            });
            return rows;
        }
        const source = visibleResults.length ? visibleResults : currentResults;
        return source.map((r, idx) => ({
            query: currentQueryPreviewName || 'query',
            direction: lastQueryDirection,
            rank: r.rank || idx + 1,
            filename: r.filename,
            score: r.score,
            match_percent: r.match_percent,
            image_url: r.image_url,
        }));
    }

    exportJsonBtn?.addEventListener('click', () => {
        const rows = collectExportRows();
        if (!rows.length) {
            showToast('Run a search before exporting results.', 'info');
            return;
        }
        triggerDownloadBlob(
            `geosat_results_${Date.now()}.json`,
            JSON.stringify({ direction: lastQueryDirection, count: rows.length, results: rows }, null, 2),
            'application/json'
        );
        showToast(`Exported ${rows.length} rows to JSON.`, 'success');
    });

    exportCsvBtn?.addEventListener('click', () => {
        const rows = collectExportRows();
        if (!rows.length) {
            showToast('Run a search before exporting results.', 'info');
            return;
        }
        const headers = ['query', 'direction', 'rank', 'filename', 'score', 'match_percent', 'image_url'];
        const lines = [headers.join(',')];
        rows.forEach(row => {
            lines.push(headers.map(h => sanitizeCsvCell(row[h])).join(','));
        });
        triggerDownloadBlob(
            `geosat_results_${Date.now()}.csv`,
            lines.join('\n'),
            'text/csv;charset=utf-8'
        );
        showToast(`Exported ${rows.length} rows to CSV.`, 'success');
    });

    function renderEmbeddingSummary(container, data) {
        if (!container) return;
        const vec = Array.isArray(data.embedding) ? data.embedding : [];
        const bucketCount = 32;
        const bucketSize = Math.max(1, Math.floor(vec.length / bucketCount));
        const bars = [];
        for (let i = 0; i < bucketCount; i++) {
            const slice = vec.slice(i * bucketSize, (i + 1) * bucketSize);
            const avg = slice.length ? slice.reduce((a, b) => a + b, 0) / slice.length : 0;
            const height = Math.max(2, Math.min(18, Math.round(Math.abs(avg) * 180)));
            const y = avg >= 0 ? 20 - height : 20;
            const fill = avg >= 0 ? '#2563eb' : '#f59e0b';
            bars.push(`<rect x="${i * 8 + 1}" y="${y}" width="6" height="${height}" rx="1" fill="${fill}" />`);
        }

        const topDims = vec
            .map((val, idx) => ({ idx, val }))
            .sort((a, b) => Math.abs(b.val) - Math.abs(a.val))
            .slice(0, 5);

        container.innerHTML = `
            <div class="meta-section-label">256-D Embedding · ${escapeHtml(String(data.kind || '').toUpperCase())}</div>
            <div class="meta-kv"><span class="meta-kv-key">Query</span><span class="meta-kv-value">${escapeHtml(data.query || '—')}</span></div>
            <div class="meta-kv"><span class="meta-kv-key">Dim / L2 norm</span><span class="meta-kv-value">${data.embedding_dimension ?? vec.length} · ${data.l2_norm ?? '1.0'}</span></div>
            <div class="meta-kv"><span class="meta-kv-key">Encode time</span><span class="meta-kv-value">${data.latency_ms ?? '—'} ms${data.tta ? ' (TTA)' : ''}</span></div>
            <svg class="embedding-sparkline" viewBox="0 0 ${bucketCount * 8} 40" preserveAspectRatio="none" aria-label="Embedding vector summary">
                <line x1="0" y1="20" x2="${bucketCount * 8}" y2="20" stroke="currentColor" stroke-opacity="0.2" stroke-width="1" />
                ${bars.join('')}
            </svg>
            <div class="embedding-dims-list">
                ${topDims.map(d => `<span class="embedding-dim-chip">d[${d.idx}]=${d.val >= 0 ? '+' : ''}${Number(d.val).toFixed(3)}</span>`).join('')}
            </div>
        `;
        container.style.display = 'block';
    }

    async function inspectEmbeddingFor({ file = null, filename = null, kind = 'sar', container }) {
        const ttaEnabled = Boolean(ttaCheckbox && ttaCheckbox.checked);
        try {
            let fetchOptions;
            if (file) {
                const formData = new FormData();
                formData.append('file', file);
                formData.append('kind', kind);
                formData.append('tta', String(ttaEnabled));
                fetchOptions = { method: 'POST', headers: getAuthHeaders(), body: formData };
            } else {
                fetchOptions = {
                    method: 'POST',
                    headers: getAuthHeaders({ 'Content-Type': 'application/json' }),
                    body: JSON.stringify({ filename, kind, tta: ttaEnabled }),
                };
            }
            const resp = await fetch(`${API_BASE}/api/embeddings/encode`, fetchOptions);
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
            renderEmbeddingSummary(container, data);
            showToast(`Encoded ${kind.toUpperCase()} vector in ${data.latency_ms}ms.`, 'success');
        } catch (err) {
            showToast(`Embedding encode failed: ${err.message}`, 'error');
        }
    }

    inspectQueryEmbeddingBtn?.addEventListener('click', () => {
        const kind = getQueryKind();
        if (selectedFile) {
            inspectEmbeddingFor({ file: selectedFile, kind, container: queryEmbeddingBox });
        } else if (selectedArchiveFile) {
            inspectEmbeddingFor({ filename: selectedArchiveFile, kind, container: queryEmbeddingBox });
        } else {
            showToast('Select or upload an image first.', 'info');
        }
    });

    // ============================================================
                      // Animate Scroll bar

    function animateScores() {
        document.querySelectorAll('.score-bar').forEach(bar => {
            const score = parseFloat(bar.dataset.score);
            if (!isNaN(score)) {
                bar.style.width = score + '%';
            }
        });
    }

    // ============================================================
                          // ScoreColor

    function scoreColor(s) {
        return s >= 85 ? 'var(--color-text-success)' :
               s >= 70 ? 'var(--color-text-warning)' :
               'var(--color-text-danger)';
    }

    // ============================================================
                      // View Results (click card)

    function updateCompareView() {
        if (!viewerStage || !vwComparePane) return;
        const canCompare = compareSarActive && Boolean(currentQueryPreviewUrl);
        vwComparePane.style.display = canCompare ? 'flex' : 'none';
        viewerStage.classList.toggle('compare-active', canCompare);
        compareToggleBtn?.classList.toggle('active-toggle', compareSarActive);
        if (vwCompareBadge) {
            vwCompareBadge.textContent = lastQueryDirection === 'optical_to_sar' ? 'Query Optical' : 'Query SAR';
        }
        if (canCompare && vwSarImage) {
            vwSarImage.src = currentQueryPreviewUrl;
            if (vwSarLabel) vwSarLabel.textContent = currentQueryPreviewName || 'Query';
        }
    }

    compareToggleBtn?.addEventListener('click', () => {
        compareSarActive = !compareSarActive;
        updateCompareView();
    });

    function viewResult(index) {
        const res = visibleResults[index] || currentResults[index];
        if (!res) return;
        selectedResultIndex = index;
        selectedResult = res;

        // Populate viewer
        const filename = res.filename || 'unknown';
        const score = res.match_percent || 0;
        const safeUrl = sanitizeImageUrl(res.image_url);

        // Show image
        if (safeUrl) {
            vwImage.src = safeUrl;
            vwImage.style.display = 'block';
            vwImage.onerror = () => { vwImage.src = 'images/placeholder.svg'; };
        } else {
            vwImage.src = 'images/placeholder.svg';
            vwImage.style.display = 'block';
        }

        const total = visibleResults.length || currentResults.length;
        if (viewerIndexPill) viewerIndexPill.textContent = `${index + 1} / ${total}`;
        if (prevResultBtn) prevResultBtn.disabled = index <= 0;
        if (nextResultBtn) nextResultBtn.disabled = index >= total - 1;
        updateCompareView();

        // Set metadata
        const sensor = lastQueryDirection === 'optical_to_sar' ? 'SAR' : 'Optical';
        const date = filename.match(/\d{4}-\d{2}-\d{2}/) ? filename.match(/\d{4}-\d{2}-\d{2}/)[0] : '—';
        const coords = '—';
        const cloud = '—';
        const resStr = '10m';

        vwSensorBadge.textContent = sensor.split(' ')[0];
        vwDateBadge.textContent = date;
        vwTitle.textContent = filename;
        vwScoreBar.style.width = score + '%';
        vwScoreBar.style.background = scoreColor(score);
        vwScoreVal.textContent = score + '%';
        vwScoreVal.style.color = scoreColor(score);

        mdSensor.textContent = sensor;
        mdDate.textContent = date;
        mdCoords.textContent = coords;
        mdCloud.textContent = cloud === '—' ? '—' : `${cloud}%`;
        if (mdCosine) mdCosine.textContent = res.score != null ? Number(res.score).toFixed(4) : '—';
        if (mdRank) mdRank.textContent = res.rank != null ? `#${res.rank}` : `#${index + 1}`;
        mdRes.textContent = resStr;

        // Setup download button cleanly
        downloadBtn.onclick = () => {
            if (!safeUrl) return;
            const link = document.createElement('a');
            link.href = safeUrl;
            link.download = filename;
            link.target = '_blank';
            link.rel = 'noopener noreferrer';
            document.body.appendChild(link);
            link.click();
            link.remove();
        };

        if (findSimilarBtn) {
            findSimilarBtn.onclick = () => {
                const reverseDirection = lastQueryDirection === 'optical_to_sar' ? 'sar_to_optical' : 'optical_to_sar';
                const targetKind = getTargetKind(lastQueryDirection);
                if (directionSelect) directionSelect.value = reverseDirection;
                syncDirectionUI();
                selectedArchiveFile = filename;
                selectedArchiveKind = targetKind;
                currentQueryPreviewUrl = `${API_BASE}/api/image/${targetKind}/${encodeURIComponent(filename)}`;
                currentQueryPreviewName = filename;
                selectedFile = null;
                updateQueryPreview();
                navigateTo('search');
                doSearch();
            };
        }

        if (viewerEmbeddingBox) {
            viewerEmbeddingBox.style.display = 'none';
            viewerEmbeddingBox.innerHTML = '';
        }

        navigateTo('viewer');
    }

    inspectEmbeddingBtn?.addEventListener('click', () => {
        if (!selectedResult?.filename) return;
        const targetKind = getTargetKind(lastQueryDirection);
        inspectEmbeddingFor({
            filename: selectedResult.filename,
            kind: targetKind,
            container: viewerEmbeddingBox,
        });
    });

    prevResultBtn?.addEventListener('click', () => {
        if (selectedResultIndex > 0) viewResult(selectedResultIndex - 1);
    });
    nextResultBtn?.addEventListener('click', () => {
        const total = visibleResults.length || currentResults.length;
        if (selectedResultIndex < total - 1) viewResult(selectedResultIndex + 1);
    });

    // ============================================================
                    // Dashboard: fetch /api/status, /api/metrics, /api/models/info

    function showDashBanner(message, variant = '') {
        if (!dashActionStatus) return;
        dashActionStatus.className = 'dash-action-status' + (variant ? ` ${variant}` : '');
        dashActionStatus.textContent = message;
        dashActionStatus.style.display = 'block';
    }

    async function fetchDashboardStatus() {
        try {
            const [statusResp, metricsResp, modelsResp] = await Promise.all([
                fetch(`${API_BASE}/api/status`),
                fetch(`${API_BASE}/api/metrics`),
                fetch(`${API_BASE}/api/models/info`),
            ]);
            if (!statusResp.ok || !metricsResp.ok) throw new Error('Status API error');
            const data = await statusResp.json();
            const metrics = await metricsResp.json();
            const modelsInfo = modelsResp.ok ? await modelsResp.json() : null;

            dashIndexed.textContent = data.optical_images ?? '—';
            if (dashSarCount) dashSarCount.textContent = `${data.sar_images ?? 0} SAR · ${data.optical_images ?? 0} Optical`;

            dashIndexStatus.textContent = data.cache_loaded_in_memory
                ? 'In Memory ✓'
                : (data.embedding_cache_found ? 'On Disk ✓' : 'Not cached');
            dashIndexStatus.style.color = (data.cache_loaded_in_memory || data.embedding_cache_found)
                ? 'var(--color-text-success)'
                : 'var(--color-text-warning)';
            if (dashMemoryHint) {
                dashMemoryHint.textContent = `mem: ${data.cache_loaded_in_memory ? 'warm' : 'cold'} · disk: ${data.embedding_cache_found ? 'yes' : 'no'}`;
            }

            dashEncoder.textContent = modelsInfo?.backbone || 'ResNet18';
            const sarParams = modelsInfo?.sar_encoder?.total_params;
            if (dashParamsHint) {
                dashParamsHint.textContent = sarParams
                    ? `${(sarParams / 1e6).toFixed(1)}M params/encoder`
                    : 'Dual ResNet18 encoders';
            }

            const p50 = metrics.p50_latency_ms ?? metrics.average_latency_ms;
            dashQueryTime.textContent = p50 == null ? '—' : `${p50}ms`;
            if (dashUptimeHint) {
                dashUptimeHint.textContent = metrics.uptime_seconds != null ? `uptime: ${metrics.uptime_seconds}s` : 'uptime: —';
            }

            if (dashPercentiles) {
                const p50s = metrics.p50_latency_ms != null ? `${metrics.p50_latency_ms}ms` : '—';
                const p95s = metrics.p95_latency_ms != null ? `${metrics.p95_latency_ms}ms` : '—';
                const p99s = metrics.p99_latency_ms != null ? `${metrics.p99_latency_ms}ms` : '—';
                dashPercentiles.textContent = `${p50s} / ${p95s} / ${p99s}`;
            }
            if (dashQueryCounts) {
                dashQueryCounts.textContent = `${metrics.total_queries ?? 0} total · ${metrics.failed_queries ?? 0} failed`;
            }
            if (dashRateLimit) {
                dashRateLimit.textContent = `${data.rate_limit_per_minute ?? '—'} req/min (${metrics.rate_limited_queries ?? 0} blocked)`;
            }

            dashDim.textContent = data.embedding_dimension ?? '—';
            if (dashFrameworkDevice) dashFrameworkDevice.textContent = `${data.framework ?? 'PyTorch'} / ${data.device ?? '—'}`;
            if (dashBatch) dashBatch.textContent = `${data.batch_size ?? '—'} · TTA ${modelsInfo?.tta_supported ? 'ready' : 'off'}`;

            const bench = data.evaluation_benchmark;
            const diag = data.embedding_diagnostics;
            if (dashEvalRecall) {
                dashEvalRecall.textContent = bench ? `${bench['R@1']}% / ${bench['R@5']}%` : 'Run evaluate.py';
            }
            if (dashEvalMrr) {
                const mrrVal = bench?.MRR != null ? bench.MRR : '—';
                const marginVal = diag?.contrastive_margin != null ? diag.contrastive_margin : '—';
                dashEvalMrr.textContent = `${mrrVal} / ${marginVal}`;
            }

            document.querySelector('.status-text').textContent =
                data.dataset_found ? `Index online · ${data.optical_images}` : 'Dataset unavailable';
            if (metrics.failed_queries > 0) {
                document.querySelector('.status-text').textContent += ` · ${metrics.failed_queries} failed`;
            }
        } catch (err) {
            console.error('Dashboard fetch error:', err);
            dashIndexed.textContent = '⚠️';
            dashIndexStatus.textContent = 'Offline';
        }
    }

    dashRefreshBtn?.addEventListener('click', async () => {
        await fetchDashboardStatus();
        showDashBanner('Telemetry refreshed from backend.', 'success');
    });

    warmupCacheBtn?.addEventListener('click', async () => {
        warmupCacheBtn.disabled = true;
        showDashBanner('Warming up encoders and optical embedding cache...');
        try {
            const resp = await fetch(`${API_BASE}/api/cache/warmup`, {
                method: 'POST',
                headers: getAuthHeaders(),
            });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
            showDashBanner(`Cache warm (${data.cached_images} images in ${data.elapsed_ms}ms).`, 'success');
            await fetchDashboardStatus();
        } catch (err) {
            showDashBanner(`Warmup failed: ${err.message}`, 'error');
        } finally {
            warmupCacheBtn.disabled = false;
        }
    });

    invalidateCacheBtn?.addEventListener('click', async () => {
        invalidateCacheBtn.disabled = true;
        try {
            const resp = await authFetch(`${API_BASE}/api/cache/invalidate`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ disk: false }),
            });
            const data = await resp.json().catch(() => ({}));
            if (resp.status === 401) {
                showDashBanner('Sign in required to clear the server cache.', 'error');
                openAuthModal('login');
                return;
            }
            if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
            showDashBanner('In-memory embedding cache cleared.', 'success');
            await fetchDashboardStatus();
        } catch (err) {
            showDashBanner(`Cache clear failed: ${err.message}`, 'error');
        } finally {
            invalidateCacheBtn.disabled = false;
        }
    });

    // ============================================================
                      // Query Log (static mock)

    function renderLog() {
        const rows = document.getElementById('log-rows');
        const queries = document.getElementById('log-queries');
        const results = document.getElementById('log-results');
        const times = document.getElementById('log-times');

        rows.innerHTML = queryLog.map((l, i) =>
            `<div class="log-cell">${l.t}${i === 0 ? ' <span class="live-dot"></span>' : ''}</div>`
        ).join('');
        queries.innerHTML = queryLog.map(l => `<div class="log-cell query-text">${escapeHtml(l.q)}</div>`).join('');
        results.innerHTML = queryLog.map(l => `<div class="log-cell result-count">${l.r}</div>`).join('');
        times.innerHTML = queryLog.map(l =>
            `<div class="log-cell" style="color:${l.ms > 300 ? 'var(--color-text-warning)' : 'var(--color-text-tertiary)'}">${l.ms}ms</div>`
        ).join('');
    }

    // ============================================================
                    // Tab Switching (Search page)

    document.querySelectorAll('.query-tab').forEach(tab => {
        tab.addEventListener('click', function() {
            const mode = this.dataset.tab;
            if (mode === 'text') {
                showSearchError('Text query is not yet supported — please use Image upload or SAR archive.');
                return;
            }
            document.querySelectorAll('.query-tab').forEach(t => t.classList.remove('active'));
            this.classList.add('active');
            searchStatus.style.display = 'none';

            if (mode === 'archive') {
                uploadArea.style.display = 'none';
                archiveBrowser.style.display = 'block';
                if (batchPanel) batchPanel.style.display = 'none';
                if (searchBtn) searchBtn.style.display = '';
                loadArchiveSamples();
            } else if (mode === 'batch') {
                uploadArea.style.display = 'none';
                archiveBrowser.style.display = 'none';
                if (batchPanel) batchPanel.style.display = 'block';
                if (searchBtn) searchBtn.style.display = 'none';
                loadBatchTiles();
            } else {
                uploadArea.style.display = 'block';
                archiveBrowser.style.display = 'none';
                if (batchPanel) batchPanel.style.display = 'none';
                if (searchBtn) searchBtn.style.display = '';
            }
        });
    });

    // ============================================================
                            // Reset Retrieval Parameters

    resetParamsBtn?.addEventListener('click', function() {
        if (directionSelect) directionSelect.value = 'sar_to_optical';
        if (topKSelect) topKSelect.value = '6';
        if (minScoreRange) minScoreRange.value = '0';
        if (minScoreVal) minScoreVal.textContent = '0%';
        if (ttaCheckbox) ttaCheckbox.checked = false;
        if (rerankCheckbox) rerankCheckbox.checked = false;
        syncDirectionUI();
        if (archiveBrowser && archiveBrowser.style.display !== 'none') {
            loadArchiveSamples();
        }
    });

    // ============================================================
                        // Authentication & Session

    const AUTH_STORAGE_KEY = 'geosat_auth_token';
    const AUTH_REFRESH_KEY = 'geosat_refresh_token';
    let authMode = 'login';
    let currentUser = null;
    let refreshInFlight = null;

    const authStatusRow = document.getElementById('authStatusRow');
    const authModal = document.getElementById('authModal');
    const closeAuthBtn = document.getElementById('closeAuthBtn');
    const authForm = document.getElementById('authForm');
    const authUsername = document.getElementById('authUsername');
    const authPassword = document.getElementById('authPassword');
    const authError = document.getElementById('authError');
    const authSubmitBtn = document.getElementById('authSubmitBtn');

    // Account Security & Admin RBAC modal refs
    const accountModal = document.getElementById('accountModal');
    const closeAccountBtn = document.getElementById('closeAccountBtn');
    const adminTabBtn = document.getElementById('adminTabBtn');
    const acctPanePassword = document.getElementById('acctPanePassword');
    const acctPaneKeys = document.getElementById('acctPaneKeys');
    const acctPaneAdmin = document.getElementById('acctPaneAdmin');
    const passwordForm = document.getElementById('passwordForm');
    const currentPasswordInput = document.getElementById('currentPasswordInput');
    const newPasswordInput = document.getElementById('newPasswordInput');
    const passwordMsg = document.getElementById('passwordMsg');
    const changePasswordBtn = document.getElementById('changePasswordBtn');
    const apiKeyForm = document.getElementById('apiKeyForm');
    const apiKeyLabelInput = document.getElementById('apiKeyLabelInput');
    const apiKeyScopesInput = document.getElementById('apiKeyScopesInput');
    const createApiKeyBtn = document.getElementById('createApiKeyBtn');
    const createdApiKeyBanner = document.getElementById('createdApiKeyBanner');
    const createdApiKeyValue = document.getElementById('createdApiKeyValue');
    const copyApiKeyBtn = document.getElementById('copyApiKeyBtn');
    const apiKeysList = document.getElementById('apiKeysList');
    const adminUsersList = document.getElementById('adminUsersList');
    const auditEventFilter = document.getElementById('auditEventFilter');
    const auditUsernameFilter = document.getElementById('auditUsernameFilter');
    const refreshAuditBtn = document.getElementById('refreshAuditBtn');
    const adminAuditList = document.getElementById('adminAuditList');

    function getAuthToken() {
        return sessionStorage.getItem(AUTH_STORAGE_KEY) || '';
    }

    function getRefreshToken() {
        return sessionStorage.getItem(AUTH_REFRESH_KEY) || '';
    }

    function storeSessionTokens(data) {
        if (data?.access_token) sessionStorage.setItem(AUTH_STORAGE_KEY, data.access_token);
        if (data?.refresh_token) sessionStorage.setItem(AUTH_REFRESH_KEY, data.refresh_token);
    }

    function clearSessionTokens() {
        sessionStorage.removeItem(AUTH_STORAGE_KEY);
        sessionStorage.removeItem(AUTH_REFRESH_KEY);
    }

    function getAuthHeaders(extra = {}) {
        const token = getAuthToken();
        const headers = { ...extra };
        if (token) {
            headers['Authorization'] = `Bearer ${token}`;
        }
        return headers;
    }

    async function tryRefreshSession() {
        const refreshToken = getRefreshToken();
        if (!refreshToken) return false;
        if (refreshInFlight) return refreshInFlight;

        refreshInFlight = (async () => {
            try {
                const resp = await fetch(`${API_BASE}/api/auth/refresh`, {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ refresh_token: refreshToken }),
                });
                if (!resp.ok) throw new Error('Refresh rejected');
                const data = await resp.json();
                storeSessionTokens(data);
                if (data.user) currentUser = data.user;
                return true;
            } catch {
                clearSessionTokens();
                currentUser = null;
                renderAuthStatus();
                return false;
            } finally {
                refreshInFlight = null;
            }
        })();
        return refreshInFlight;
    }

    async function authFetch(url, options = {}) {
        const resp = await fetch(url, {
            ...options,
            headers: getAuthHeaders(options.headers || {}),
        });
        if (resp.status === 401 && getRefreshToken()) {
            const refreshed = await tryRefreshSession();
            if (refreshed) {
                return fetch(url, {
                    ...options,
                    headers: getAuthHeaders(options.headers || {}),
                });
            }
        }
        return resp;
    }

    function renderAuthStatus() {
        if (!authStatusRow) return;
        if (currentUser) {
            authStatusRow.innerHTML = `
                <div class="auth-user-pill">
                    <span class="auth-user-name" title="${escapeHtml(currentUser.username)} (${escapeHtml(currentUser.role)})">
                        <i class="ti ti-user-check" aria-hidden="true"></i> ${escapeHtml(currentUser.username)}
                    </span>
                    <div class="account-row-actions">
                        <button class="auth-logout-btn" id="accountSettingsBtn" type="button" title="Security, API keys & RBAC"><i class="ti ti-settings" aria-hidden="true"></i></button>
                        <button class="auth-logout-btn" id="logoutBtn" type="button">Sign out</button>
                    </div>
                </div>
            `;
            document.getElementById('accountSettingsBtn')?.addEventListener('click', () => openAccountModal('password'));
            document.getElementById('logoutBtn')?.addEventListener('click', handleLogout);
        } else {
            authStatusRow.innerHTML = `
                <button class="auth-trigger-btn" id="openAuthBtn" type="button">
                    <i class="ti ti-lock" aria-hidden="true"></i> Sign in
                </button>
            `;
            document.getElementById('openAuthBtn')?.addEventListener('click', () => openAuthModal('login'));
        }
    }

    function switchAccountTab(tabName) {
        document.querySelectorAll('[data-acct-tab]').forEach(btn => {
            btn.classList.toggle('active', btn.dataset.acctTab === tabName);
        });
        if (acctPanePassword) acctPanePassword.style.display = tabName === 'password' ? 'flex' : 'none';
        if (acctPaneKeys) acctPaneKeys.style.display = tabName === 'keys' ? 'flex' : 'none';
        if (acctPaneAdmin) acctPaneAdmin.style.display = tabName === 'admin' ? 'flex' : 'none';
        if (tabName === 'keys') loadApiKeys();
        if (tabName === 'admin' && currentUser?.role === 'admin') {
            loadAdminUsers();
            loadAdminAudit();
        }
    }

    function openAccountModal(tab = 'password') {
        if (!accountModal || !currentUser) return;
        if (adminTabBtn) {
            adminTabBtn.style.display = currentUser.role === 'admin' ? '' : 'none';
        }
        if (passwordMsg) passwordMsg.style.display = 'none';
        if (createdApiKeyBanner) createdApiKeyBanner.style.display = 'none';
        accountModal.style.display = 'flex';
        switchAccountTab(tab);
    }

    function closeAccountModal() {
        if (accountModal) accountModal.style.display = 'none';
    }

    document.querySelectorAll('[data-acct-tab]').forEach(btn => {
        btn.addEventListener('click', () => switchAccountTab(btn.dataset.acctTab || 'password'));
    });
    closeAccountBtn?.addEventListener('click', closeAccountModal);
    accountModal?.addEventListener('click', (e) => {
        if (e.target === accountModal) closeAccountModal();
    });

    passwordForm?.addEventListener('submit', async (e) => {
        e.preventDefault();
        if (passwordMsg) passwordMsg.style.display = 'none';
        if (changePasswordBtn) changePasswordBtn.disabled = true;
        try {
            const resp = await authFetch(`${API_BASE}/api/auth/password`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    current_password: currentPasswordInput?.value || '',
                    new_password: newPasswordInput?.value || '',
                }),
            });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
            if (currentPasswordInput) currentPasswordInput.value = '';
            if (newPasswordInput) newPasswordInput.value = '';
            clearSessionTokens();
            currentUser = null;
            renderAuthStatus();
            closeAccountModal();
            openAuthModal('login');
            showToast(`Password rotated (v${data.token_version}). Sign in with your new password.`, 'success');
        } catch (err) {
            if (passwordMsg) {
                passwordMsg.textContent = err.message;
                passwordMsg.style.display = 'block';
            }
        } finally {
            if (changePasswordBtn) changePasswordBtn.disabled = false;
        }
    });

    async function loadApiKeys() {
        if (!apiKeysList) return;
        apiKeysList.innerHTML = '<div class="archive-loading">Loading API keys...</div>';
        try {
            const resp = await authFetch(`${API_BASE}/api/auth/keys`);
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
            const keys = data.keys || [];
            if (!keys.length) {
                apiKeysList.innerHTML = '<div class="archive-loading">No API keys created yet.</div>';
                return;
            }
            apiKeysList.innerHTML = '';
            keys.forEach(k => {
                const row = document.createElement('div');
                row.className = 'account-row';
                row.innerHTML = `
                    <div class="account-row-meta">
                        <div class="account-row-title">${escapeHtml(k.label)} · <code>${escapeHtml(k.key_prefix)}...</code></div>
                        <div class="account-row-sub">scopes: ${escapeHtml((k.scopes || []).join(', '))} · ${k.is_revoked ? 'REVOKED' : 'ACTIVE'}</div>
                    </div>
                    <div class="account-row-actions"></div>
                `;
                const actions = row.querySelector('.account-row-actions');
                if (!k.is_revoked) {
                    const revBtn = document.createElement('button');
                    revBtn.type = 'button';
                    revBtn.className = 'btn-sm';
                    revBtn.textContent = 'Revoke';
                    revBtn.addEventListener('click', async () => {
                        const r = await authFetch(`${API_BASE}/api/auth/keys/${k.id}`, { method: 'DELETE' });
                        if (r.ok) {
                            showToast(`Revoked key ${k.key_prefix}`, 'info');
                            loadApiKeys();
                        }
                    });
                    actions.appendChild(revBtn);
                }
                apiKeysList.appendChild(row);
            });
        } catch (err) {
            apiKeysList.innerHTML = `<div class="archive-loading">${escapeHtml(err.message)}</div>`;
        }
    }

    apiKeyForm?.addEventListener('submit', async (e) => {
        e.preventDefault();
        if (createApiKeyBtn) createApiKeyBtn.disabled = true;
        const label = (apiKeyLabelInput?.value || 'default').trim() || 'default';
        const scopes = (apiKeyScopesInput?.value || 'read,retrieve')
            .split(',')
            .map(s => s.trim())
            .filter(Boolean);
        try {
            const resp = await authFetch(`${API_BASE}/api/auth/keys`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ label, scopes: scopes.length ? scopes : ['read', 'retrieve'] }),
            });
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
            if (createdApiKeyValue && createdApiKeyBanner) {
                createdApiKeyValue.textContent = data.api_key;
                createdApiKeyBanner.style.display = 'block';
            }
            showToast('Scoped API key minted.', 'success');
            loadApiKeys();
        } catch (err) {
            showToast(`Failed to mint API key: ${err.message}`, 'error');
        } finally {
            if (createApiKeyBtn) createApiKeyBtn.disabled = false;
        }
    });

    copyApiKeyBtn?.addEventListener('click', async () => {
        const val = createdApiKeyValue?.textContent || '';
        if (!val) return;
        await navigator.clipboard?.writeText(val).catch(() => {});
        showToast('API key copied to clipboard.', 'info');
    });

    async function loadAdminUsers() {
        if (!adminUsersList) return;
        adminUsersList.innerHTML = '<div class="archive-loading">Loading users...</div>';
        try {
            const resp = await authFetch(`${API_BASE}/api/auth/users`);
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
            const users = data.users || [];
            adminUsersList.innerHTML = '';
            users.forEach(u => {
                const row = document.createElement('div');
                row.className = 'account-row';
                row.innerHTML = `
                    <div class="account-row-meta">
                        <div class="account-row-title">${escapeHtml(u.username)} (${escapeHtml(u.role)})</div>
                        <div class="account-row-sub">v${u.token_version ?? 1} · ${u.is_active ? 'active' : 'disabled'}</div>
                    </div>
                    <div class="account-row-actions"></div>
                `;
                const actions = row.querySelector('.account-row-actions');
                if (u.username !== currentUser?.username) {
                    const roleBtn = document.createElement('button');
                    roleBtn.type = 'button';
                    roleBtn.className = 'btn-sm';
                    const nextRole = u.role === 'admin' ? 'analyst' : 'admin';
                    roleBtn.textContent = `Set ${nextRole}`;
                    roleBtn.addEventListener('click', async () => {
                        const r = await authFetch(`${API_BASE}/api/auth/users/${encodeURIComponent(u.username)}`, {
                            method: 'PATCH',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ role: nextRole }),
                        });
                        if (r.ok) {
                            showToast(`Updated ${u.username} to ${nextRole}.`, 'success');
                            loadAdminUsers();
                        }
                    });
                    const activeBtn = document.createElement('button');
                    activeBtn.type = 'button';
                    activeBtn.className = 'btn-sm';
                    activeBtn.textContent = u.is_active ? 'Disable' : 'Enable';
                    activeBtn.addEventListener('click', async () => {
                        const r = await authFetch(`${API_BASE}/api/auth/users/${encodeURIComponent(u.username)}`, {
                            method: 'PATCH',
                            headers: { 'Content-Type': 'application/json' },
                            body: JSON.stringify({ is_active: !u.is_active }),
                        });
                        if (r.ok) {
                            showToast(`${u.is_active ? 'Disabled' : 'Enabled'} ${u.username}.`, 'info');
                            loadAdminUsers();
                        }
                    });
                    actions.appendChild(roleBtn);
                    actions.appendChild(activeBtn);
                }
                adminUsersList.appendChild(row);
            });
        } catch (err) {
            adminUsersList.innerHTML = `<div class="archive-loading">${escapeHtml(err.message)}</div>`;
        }
    }

    async function loadAdminAudit() {
        if (!adminAuditList) return;
        adminAuditList.innerHTML = '<div class="archive-loading">Loading audit log...</div>';
        const params = new URLSearchParams({ limit: '25' });
        const ev = auditEventFilter?.value?.trim();
        const un = auditUsernameFilter?.value?.trim();
        if (ev) params.set('event', ev);
        if (un) params.set('username', un);

        try {
            const resp = await authFetch(`${API_BASE}/api/auth/audit?${params.toString()}`);
            const data = await resp.json().catch(() => ({}));
            if (!resp.ok) throw new Error(data.error || `HTTP ${resp.status}`);
            const events = data.events || [];
            if (!events.length) {
                adminAuditList.innerHTML = '<div class="archive-loading">No matching audit entries.</div>';
                return;
            }
            adminAuditList.innerHTML = events.map(evItem => `
                <div class="account-row">
                    <div class="account-row-meta">
                        <div class="account-row-title">${escapeHtml(evItem.event)} · ${escapeHtml(evItem.username || 'anon')}</div>
                        <div class="account-row-sub">${escapeHtml(evItem.detail || '')} (${escapeHtml(evItem.client_ip || '')})</div>
                    </div>
                </div>
            `).join('');
        } catch (err) {
            adminAuditList.innerHTML = `<div class="archive-loading">${escapeHtml(err.message)}</div>`;
        }
    }

    refreshAuditBtn?.addEventListener('click', loadAdminAudit);

    function openAuthModal(mode = 'login') {
        authMode = mode;
        document.querySelectorAll('.auth-mode-tab').forEach(tab => {
            tab.classList.toggle('active', tab.dataset.authMode === mode);
        });
        authPassword.setAttribute('autocomplete', mode === 'register' ? 'new-password' : 'current-password');
        authSubmitBtn.textContent = mode === 'register' ? 'Create account' : 'Sign in';
        authError.style.display = 'none';
        authError.textContent = '';
        authModal.style.display = 'flex';
        authUsername.focus();
    }

    function closeAuthModal() {
        if (authModal) authModal.style.display = 'none';
    }

    document.querySelectorAll('.auth-mode-tab').forEach(tab => {
        tab.addEventListener('click', () => openAuthModal(tab.dataset.authMode || 'login'));
    });
    closeAuthBtn?.addEventListener('click', closeAuthModal);
    authModal?.addEventListener('click', (e) => {
        if (e.target === authModal) closeAuthModal();
    });
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && authModal && authModal.style.display === 'flex') {
            closeAuthModal();
        }
    });

    authForm?.addEventListener('submit', async (e) => {
        e.preventDefault();
        authError.style.display = 'none';
        authSubmitBtn.disabled = true;
        const endpoint = authMode === 'register' ? '/api/auth/register' : '/api/auth/login';

        try {
            const response = await fetch(`${API_BASE}${endpoint}`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    username: authUsername.value.trim(),
                    password: authPassword.value,
                }),
            });
            const data = await response.json().catch(() => ({}));
            if (!response.ok) {
                throw new Error(data.error || `Authentication failed (HTTP ${response.status})`);
            }
            storeSessionTokens(data);
            currentUser = data.user;
            authPassword.value = '';
            renderAuthStatus();
            closeAuthModal();
            showToast(`Signed in as ${data.user.username}`, 'success');
        } catch (err) {
            authError.textContent = err.message;
            authError.style.display = 'block';
        } finally {
            authSubmitBtn.disabled = false;
        }
    });

    async function handleLogout() {
        const token = getAuthToken();
        if (token) {
            await fetch(`${API_BASE}/api/auth/logout`, {
                method: 'POST',
                headers: getAuthHeaders(),
            }).catch(() => {});
        }
        clearSessionTokens();
        currentUser = null;
        renderAuthStatus();
        showToast('Signed out cleanly.', 'info');
    }

    async function checkAuthSession() {
        const token = getAuthToken();
        if (!token && !getRefreshToken()) {
            renderAuthStatus();
            return;
        }
        try {
            const response = await authFetch(`${API_BASE}/api/auth/me`);
            if (!response.ok) throw new Error('Session expired');
            currentUser = await response.json();
        } catch {
            clearSessionTokens();
            currentUser = null;
        }
        renderAuthStatus();
    }

    // ============================================================
                        // Theme, Toasts & Keyboard Nav

    const themeToggleBtn = document.getElementById('themeToggleBtn');
    const toastContainer = document.getElementById('toastContainer');
    const THEME_STORAGE_KEY = 'geosat_theme';

    function showToast(message, variant = 'info') {
        if (!toastContainer) return;
        const toast = document.createElement('div');
        toast.className = `toast ${variant}`;
        toast.textContent = message;
        toastContainer.appendChild(toast);
        setTimeout(() => {
            toast.remove();
        }, 3200);
    }

    function applyTheme(theme) {
        const isDark = theme === 'dark';
        document.documentElement.setAttribute('data-theme', isDark ? 'dark' : 'light');
        if (themeToggleBtn) {
            themeToggleBtn.innerHTML = isDark
                ? '<i class="ti ti-sun" aria-hidden="true"></i>'
                : '<i class="ti ti-moon" aria-hidden="true"></i>';
        }
    }

    themeToggleBtn?.addEventListener('click', () => {
        const current = document.documentElement.getAttribute('data-theme') === 'dark' ? 'dark' : 'light';
        const next = current === 'dark' ? 'light' : 'dark';
        localStorage.setItem(THEME_STORAGE_KEY, next);
        applyTheme(next);
    });

    document.addEventListener('keydown', (e) => {
        if (e.target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(e.target.tagName)) return;
        const viewerActive = document.getElementById('page-viewer')?.classList.contains('active');
        if (!viewerActive) return;
        if (e.key === 'ArrowLeft' && selectedResultIndex > 0) {
            viewResult(selectedResultIndex - 1);
        } else if (e.key === 'ArrowRight') {
            const total = visibleResults.length || currentResults.length;
            if (selectedResultIndex < total - 1) viewResult(selectedResultIndex + 1);
        }
    });

    // ============================================================
                                 // INIT

    applyTheme(localStorage.getItem(THEME_STORAGE_KEY) || 'light');
    syncDirectionUI();
    renderLog();
    // Set initial results page to empty
    cardGrid.innerHTML = `<div class="result-card" style="grid-column:1/-1;padding:30px;text-align:center;color:var(--color-text-tertiary);">Submit a search to see results.</div>`;
    checkAuthSession();
    fetchDashboardStatus();
    // Ensure correct active page: search is active.
    document.querySelector('.nav-btn.active')?.classList.remove('active');
    document.querySelector('.nav-btn[data-page="search"]')?.classList.add('active');
