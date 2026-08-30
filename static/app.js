document.addEventListener('DOMContentLoaded', () => {
    const form = document.getElementById('prediction-form');
    const submitBtn = document.getElementById('submit-btn');
    const btnText = document.querySelector('.btn-text');
    const spinner = document.querySelector('.spinner');
    
    const formSection = document.querySelector('.form-card');
    const resultSection = document.getElementById('result-section');
    const resetBtn = document.getElementById('reset-btn');
    
    // Result Fields
    const classPrediction = document.getElementById('class-prediction');
    const probEscape = document.getElementById('prob-escape-val');
    const numBinds = document.getElementById('num-binds-val');
    const resultBadge = document.getElementById('result-badge');
    const toast = document.getElementById('toast-message');

    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        
        // UI Loading State
        submitBtn.disabled = true;
        btnText.textContent = 'Processing Matrix...';
        spinner.classList.remove('hidden');
        
        const bindsTo = document.getElementById('binds_to').value;
        const doesntBindTo = document.getElementById('doesnt_bind_to').value;
        
        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({
                    binds_to: bindsTo,
                    doesnt_bind_to: doesntBindTo
                })
            });
            
            const result = await response.json();
            
            if (result.status === 'success') {
                const data = result.data;
                
                // Populate Metrics
                classPrediction.textContent = data.classification;
                // Add color class
                classPrediction.className = data.prediction === 1 ? 'escape' : 'no-escape';
                
                probEscape.textContent = `${data.probability_escape}%`;
                numBinds.textContent = data.num_binds;
                
                if (data.prediction === 1) {
                    resultBadge.textContent = "High Risk Variant Detected";
                    resultBadge.style.color = "#fca5a5";
                    resultBadge.style.borderColor = "#fca5a5";
                } else {
                    resultBadge.textContent = "Safe Profile";
                    resultBadge.style.color = "#6ee7b7";
                    resultBadge.style.borderColor = "#6ee7b7";
                }
                
                // Toggle sections smoothly
                formSection.style.display = "none";
                resultSection.classList.remove('hidden');
                
            } else {
                showToast(result.message);
            }
        } catch (error) {
            console.error("Prediction Error:", error);
            showToast("Server communication error. Check if the backend is running.");
        } finally {
            // Restore UI State
            submitBtn.disabled = false;
            btnText.textContent = 'Run Prediction';
            spinner.classList.add('hidden');
        }
    });

    // Reset workflow
    resetBtn.addEventListener('click', () => {
        form.reset();
        resultSection.classList.add('hidden');
        formSection.style.display = "block";
    });
    
    function showToast(message) {
        toast.textContent = message;
        toast.classList.remove('hidden');
        setTimeout(() => toast.classList.add('hidden'), 5000);
    }
});
