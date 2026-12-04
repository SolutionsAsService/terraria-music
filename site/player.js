/* One audio element for the whole page. A tape's play button toggles it; clicking or keying on a strip seeks. Loops, as the music is made to. */
(function () {
  var a = new Audio(); a.loop = true; a.preload = 'none';
  var cur = null, raf = 0;
  function tapeOf(el) { return el.closest('.tape'); }
  function btn(t) { return t.querySelector('.pl'); }
  function setOn(t, on) { t.classList.toggle('on', on); btn(t).setAttribute('aria-pressed', on ? 'true' : 'false'); }
  function head(t) {
    var d = a.duration || +t.dataset.dur || 1, f = Math.min(1, a.currentTime / d), s = t.querySelector('.strip');
    t.querySelector('.head').style.left = (f * 100) + '%';
    s.setAttribute('aria-valuenow', Math.round(a.currentTime));
  }
  function tick() { if (cur) head(cur); raf = requestAnimationFrame(tick); }
  function load(t) {
    var src = btn(t).dataset.play;
    if (cur && cur !== t) { setOn(cur, false); head(cur); }
    cur = t;
    if (a.getAttribute('data-src') !== src) { a.src = src; a.setAttribute('data-src', src); }
  }
  function toggle(t) {
    if (cur === t && !a.paused) { a.pause(); return; }
    load(t); a.play();
  }
  a.addEventListener('play', function () { if (cur) setOn(cur, true); cancelAnimationFrame(raf); tick();
    if ('mediaSession' in navigator && cur) navigator.mediaSession.metadata = new MediaMetadata({ title: btn(cur).dataset.title, artist: 'Terraria Music' }); });
  a.addEventListener('pause', function () { if (cur) setOn(cur, false); cancelAnimationFrame(raf); });
  document.addEventListener('click', function (e) {
    var p = e.target.closest('.pl'); if (p) { toggle(tapeOf(p)); return; }
    var s = e.target.closest('.strip'); if (!s) return;
    var t = tapeOf(s), r = s.getBoundingClientRect(), f = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
    load(t);
    var go = function () { a.currentTime = f * (a.duration || +t.dataset.dur); a.play(); head(t); };
    if (a.readyState > 0) go(); else { a.addEventListener('loadedmetadata', go, { once: true }); a.load(); }
  });
  document.addEventListener('keydown', function (e) {
    var s = e.target.closest && e.target.closest('.strip'); if (!s) return;
    var t = tapeOf(s);
    if (e.key === ' ' || e.key === 'Enter') { e.preventDefault(); toggle(t); }
    else if ((e.key === 'ArrowRight' || e.key === 'ArrowLeft') && cur === t) { e.preventDefault(); a.currentTime = Math.max(0, a.currentTime + (e.key === 'ArrowRight' ? 5 : -5)); head(t); }
  });
})();
