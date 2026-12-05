/* Shared header bits for every page (index, demos, wiki).
   Sisters menu: hover opens it on pointer devices (CSS); click/keyboard toggles .open. */
(function () {
    'use strict';
    const sis = document.querySelector('.site-header .sisters');
    if (!sis) return;
    const btn = sis.querySelector('.sisters-btn');
    const set = (on) => { sis.classList.toggle('open', on); btn.setAttribute('aria-expanded', on); };
    btn.addEventListener('click', () => set(!sis.classList.contains('open')));
    document.addEventListener('click', (e) => { if (!sis.contains(e.target)) set(false); });
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && sis.classList.contains('open')) { set(false); btn.focus(); }
    });
})();
