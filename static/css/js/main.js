/**
 * Main JavaScript for Face Anti-Spoofing System
 */

// Global variables
let detectionActive = false;

// DOM Ready
document.addEventListener('DOMContentLoaded', function() {
    initializeApplication();
});

/**
 * Initialize the application
 */
function initializeApplication() {
    console.log('🚀 Face Anti-Spoofing System Initialized');
    
    // Initialize tooltips
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    const tooltipList = tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });
    
    // Add loading states to buttons
    addButtonLoadingStates();
    
    // Initialize AJAX handlers
    initializeAjaxHandlers();
}

/**
 * Add loading states to buttons
 */
function addButtonLoadingStates() {
    document.addEventListener('click', function(e) {
        if (e.target.matches('.btn[data-loading-text]')) {
            const btn = e.target;
            const originalText = btn.innerHTML;
            const loadingText = btn.getAttribute('data-loading-text');
            
            btn.innerHTML = `
                <span class="loading-spinner me-2"></span>
                ${loadingText}
            `;
            btn.disabled = true;
            
            // Revert after 3 seconds (for demo)
            setTimeout(() => {
                btn.innerHTML = originalText;
                btn.disabled = false;
            }, 3000);
        }
    });
}

/**
 * Initialize AJAX request handlers
 */
function initializeAjaxHandlers() {
    // CSRF token setup for AJAX requests
    const csrfToken = document.querySelector('meta[name="csrf-token"]');
    if (csrfToken) {
        $.ajaxSetup({
            headers: {
                'X-CSRFToken': csrfToken.getAttribute('content')
            }
        });
    }
}

/**
 * Load model via AJAX
 */
function loadModel() {
    const button = event.target;
    const originalText = button.innerHTML;
    
    button.innerHTML = `
        <span class="loading-spinner me-2"></span>
        Loading Model...
    `;
    button.disabled = true;
    
    fetch('/api/load-model', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        }
    })
    .then(response => response.json())
    .then(data => {
        showNotification(data.message, data.status);
        
        if (data.status === 'success') {
            // Update UI to show model is loaded
            updateModelStatus(true);
            // Reload page after 2 seconds to reflect changes
            setTimeout(() => {
                window.location.reload();
            }, 2000);
        }
    })
    .catch(error => {
        console.error('Error loading model:', error);
        showNotification('Error loading model', 'error');
    })
    .finally(() => {
        button.innerHTML = originalText;
        button.disabled = false;
    });
}

/**
 * Start model training
 */
function startTraining() {
    if (!confirm('This will start training the model. This may take several minutes. Continue?')) {
        return;
    }
    
    const button = event.target;
    const originalText = button.innerHTML;
    
    button.innerHTML = `
        <span class="loading-spinner me-2"></span>
        Training Model...
    `;
    button.disabled = true;
    
    fetch('/api/start-training', {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        }
    })
    .then(response => response.json())
    .then(data => {
        showNotification(data.message, data.status);
        
        if (data.status === 'success') {
            // Enable model loading after training
            setTimeout(() => {
                window.location.reload();
            }, 3000);
        }
    })
    .catch(error => {
        console.error('Error starting training:', error);
        showNotification('Error starting training', 'error');
    })
    .finally(() => {
        button.innerHTML = originalText;
        button.disabled = false;
    });
}

/**
 * Update model status in UI
 */
function updateModelStatus(isLoaded) {
    const statusElement = document.querySelector('.model-status');
    if (statusElement) {
        if (isLoaded) {
            statusElement.innerHTML = `
                <span class="badge bg-success">
                    <i class="fas fa-check-circle"></i> Model Loaded
                </span>
            `;
        } else {
            statusElement.innerHTML = `
                <span class="badge bg-warning">
                    <i class="fas fa-exclamation-triangle"></i> Model Not Loaded
                </span>
            `;
        }
    }
}

/**
 * Show notification/toast
 */
function showNotification(message, type = 'info') {
    // Create toast container if it doesn't exist
    let toastContainer = document.getElementById('toast-container');
    if (!toastContainer) {
        toastContainer = document.createElement('div');
        toastContainer.id = 'toast-container';
        toastContainer.className = 'toast-container position-fixed top-0 end-0 p-3';
        document.body.appendChild(toastContainer);
    }
    
    // Create toast
    const toastId = 'toast-' + Date.now();
    const toastHtml = `
        <div id="${toastId}" class="toast align-items-center text-bg-${type === 'error' ? 'danger' : type} border-0" role="alert">
            <div class="d-flex">
                <div class="toast-body">
                    <i class="fas fa-${getNotificationIcon(type)} me-2"></i>
                    ${message}
                </div>
                <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast"></button>
            </div>
        </div>
    `;
    
    toastContainer.insertAdjacentHTML('beforeend', toastHtml);
    
    // Show toast
    const toastElement = document.getElementById(toastId);
    const toast = new bootstrap.Toast(toastElement);
    toast.show();
    
    // Remove toast from DOM after it's hidden
    toastElement.addEventListener('hidden.bs.toast', function () {
        toastElement.remove();
    });
}

/**
 * Get appropriate icon for notification type
 */
function getNotificationIcon(type) {
    const icons = {
        'success': 'check-circle',
        'error': 'exclamation-triangle',
        'warning': 'exclamation-circle',
        'info': 'info-circle'
    };
    return icons[type] || 'info-circle';
}

/**
 * Format confidence percentage
 */
function formatConfidence(confidence) {
    return (confidence * 100).toFixed(1) + '%';
}

/**
 * Handle image upload for detection
 */
function handleImageUpload(event) {
    const file = event.target.files[0];
    if (!file) return;
    
    const formData = new FormData();
    formData.append('image', file);
    
    const preview = document.getElementById('image-preview');
    const result = document.getElementById('detection-result');
    
    // Show preview
    const reader = new FileReader();
    reader.onload = function(e) {
        preview.innerHTML = `<img src="${e.target.result}" class="img-fluid rounded" alt="Uploaded image">`;
    };
    reader.readAsDataURL(file);
    
    // Show loading
    result.innerHTML = `
        <div class="text-center">
            <div class="loading-spinner mx-auto mb-2"></div>
            <p>Analyzing image...</p>
        </div>
    `;
    
    // Send to server for detection
    fetch('/api/upload-image', {
        method: 'POST',
        body: formData
    })
    .then(response => response.json())
    .then(data => {
        if (data.status === 'success') {
            preview.innerHTML = `<img src="${data.processed_image}" class="img-fluid rounded" alt="Processed image">`;
            result.innerHTML = `
                <div class="alert alert-${data.result === 'REAL' ? 'success' : 'danger'}">
                    <h5><i class="fas fa-${data.result === 'REAL' ? 'check-circle' : 'exclamation-triangle'}"></i> 
                    ${data.result}</h5>
                    <p class="mb-0">Confidence: ${formatConfidence(data.confidence)}</p>
                </div>
            `;
        } else {
            result.innerHTML = `
                <div class="alert alert-danger">
                    <i class="fas fa-exclamation-triangle"></i> ${data.message}
                </div>
            `;
        }
    })
    .catch(error => {
        console.error('Error uploading image:', error);
        result.innerHTML = `
            <div class="alert alert-danger">
                <i class="fas fa-exclamation-triangle"></i> Error processing image
            </div>
        `;
    });