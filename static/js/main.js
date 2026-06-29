/*
static/js/main.js
=================
Global interactive scripts for the ISRO Urban Heat Mitigation platform.
Handles sidebar toggle, animated KPI counters, scroll-reveal, and particle effects.
*/

document.addEventListener('DOMContentLoaded', () => {
    console.log('%c🛰️ ISRO Urban Heat Mitigation System Initialized', 'color: #00c2ff; font-weight: bold; font-size: 1.2rem;');
    console.log('%cSurrogate ML Regressor: RandomForest (200 estimators)', 'color: #ff8a2b; font-size: 0.95rem;');

    // ── Mobile Sidebar Toggle ──────────────────────────────────────────────
    initSidebarToggle();

    // ── Animated KPI Counters ──────────────────────────────────────────────
    animateKPICounters();

    // ── Auto-scroll Pipeline Console ───────────────────────────────────────
    const consoleBox = document.getElementById('pipeline-console');
    if (consoleBox) {
        const observer = new MutationObserver(() => {
            consoleBox.scrollTop = consoleBox.scrollHeight;
        });
        observer.observe(consoleBox, { childList: true });
    }

    // ── Scroll Reveal Animation ────────────────────────────────────────────
    initScrollReveal();

    // ── Active Sidebar Item Tracker ────────────────────────────────────────
    highlightActiveSidebar();
});


/**
 * Sidebar Toggle (Mobile Hamburger Menu)
 */
function initSidebarToggle() {
    const sidebar = document.querySelector('.sidebar');
    const toggleBtn = document.querySelector('.sidebar-toggle');
    const overlay = document.querySelector('.sidebar-overlay');

    if (!toggleBtn || !sidebar) return;

    toggleBtn.addEventListener('click', (e) => {
        e.stopPropagation();
        sidebar.classList.toggle('open');
        if (overlay) overlay.classList.toggle('show');
    });

    if (overlay) {
        overlay.addEventListener('click', () => {
            sidebar.classList.remove('open');
            overlay.classList.remove('show');
        });
    }

    // Close sidebar on link click (mobile)
    const menuLinks = sidebar.querySelectorAll('.menu-link');
    menuLinks.forEach(link => {
        link.addEventListener('click', () => {
            if (window.innerWidth <= 992) {
                sidebar.classList.remove('open');
                if (overlay) overlay.classList.remove('show');
            }
        });
    });
}


/**
 * Animated KPI Counter Effect
 * Animates numbers from 0 to their target value on first appearance.
 */
function animateKPICounters() {
    const kpiValues = document.querySelectorAll('.kpi-value');
    if (!kpiValues.length) return;

    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting && !entry.target.dataset.animated) {
                entry.target.dataset.animated = 'true';
                animateValue(entry.target);
            }
        });
    }, { threshold: 0.3 });

    kpiValues.forEach(el => observer.observe(el));
}

function animateValue(element) {
    const text = element.innerText.trim();

    // Extract the numeric part (handles commas, decimals, negative signs, ~)
    const match = text.match(/([~\-]?)([\d,]+\.?\d*)/);
    if (!match) return;

    const prefix = text.substring(0, text.indexOf(match[0])) + match[1];
    const numStr = match[2].replace(/,/g, '');
    const targetNum = parseFloat(numStr);
    const suffix = text.substring(text.indexOf(match[0]) + match[0].length);
    const hasCommas = match[2].includes(',');
    const decimals = numStr.includes('.') ? numStr.split('.')[1].length : 0;

    if (isNaN(targetNum)) return;

    const duration = 1200;
    const startTime = performance.now();

    function update(currentTime) {
        const elapsed = currentTime - startTime;
        const progress = Math.min(elapsed / duration, 1);

        // Ease-out cubic
        const eased = 1 - Math.pow(1 - progress, 3);
        const currentVal = targetNum * eased;

        let formatted = currentVal.toFixed(decimals);
        if (hasCommas) {
            const parts = formatted.split('.');
            parts[0] = parts[0].replace(/\B(?=(\d{3})+(?!\d))/g, ',');
            formatted = parts.join('.');
        }

        element.innerText = prefix + formatted + suffix;

        if (progress < 1) {
            requestAnimationFrame(update);
        }
    }

    requestAnimationFrame(update);
}


/**
 * Scroll-Reveal: adds entrance animation to elements as they enter the viewport.
 */
function initScrollReveal() {
    const panels = document.querySelectorAll('.glass-panel, .row > [class*="col-"]');

    const observer = new IntersectionObserver((entries) => {
        entries.forEach(entry => {
            if (entry.isIntersecting) {
                entry.target.style.opacity = '1';
                entry.target.style.transform = 'translateY(0)';
                observer.unobserve(entry.target);
            }
        });
    }, {
        threshold: 0.1,
        rootMargin: '0px 0px -40px 0px'
    });

    panels.forEach((panel, index) => {
        // Only apply to panels not already animated by CSS
        if (!panel.closest('.kpi-container')) {
            panel.style.opacity = '0';
            panel.style.transform = 'translateY(20px)';
            panel.style.transition = `opacity 0.5s ease ${index * 0.04}s, transform 0.5s ease ${index * 0.04}s`;
            observer.observe(panel);
        }
    });
}


/**
 * Highlight Active Sidebar Item based on current URL path.
 */
function highlightActiveSidebar() {
    const currentPath = window.location.pathname;
    const menuItems = document.querySelectorAll('.menu-item');

    menuItems.forEach(item => {
        const link = item.querySelector('.menu-link');
        if (!link) return;
        const href = link.getAttribute('href');
        if (href === currentPath) {
            item.classList.add('active');
        }
    });
}


/**
 * Utility: Format a number with commas for display
 */
function formatNumber(num) {
    return num.toString().replace(/\B(?=(\d{3})+(?!\d))/g, ',');
}
