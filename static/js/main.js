/*
static/js/main.js
=================
Global interactive scripts for the ISRO Urban Heat Mitigation platform.
Handles sidebar toggles and logs initialization message.
*/

document.addEventListener('DOMContentLoaded', () => {
    console.log('%c🛰️ ISRO Urban Heat Mitigation System Initialized', 'color: #00c2ff; font-weight: bold; font-size: 1.2rem;');
    console.log('%cSurrogate ML Regressor: RandomForest (200 estimators)', 'color: #ff7f0e; font-size: 0.95rem;');
    
    // Auto-scroll pipeline log outputs if they are added
    const consoleBox = document.getElementById('pipeline-console');
    if (consoleBox) {
        const observer = new MutationObserver(() => {
            consoleBox.scrollTop = consoleBox.scrollHeight;
        });
        observer.observe(consoleBox, { childList: true });
    }
});
