(function () {
  'use strict';

  var $ = function (id) { return document.getElementById(id); };
  var LETTERS = ['A', 'B', 'C', 'D', 'E', 'F'];

  var state = null;

  document.getElementById('total-count').textContent = QUESTIONS.length;

  // Pré-sélection d'une séance via ?s=3
  var wanted = new URLSearchParams(location.search).get('s');
  if (wanted) {
    Array.prototype.forEach.call($('seance-checks').querySelectorAll('input'), function (cb) {
      cb.checked = (cb.value === wanted);
    });
  }

  function shuffle(arr) {
    var a = arr.slice();
    for (var i = a.length - 1; i > 0; i--) {
      var j = Math.floor(Math.random() * (i + 1));
      var t = a[i]; a[i] = a[j]; a[j] = t;
    }
    return a;
  }

  function selectedSeances() {
    return Array.prototype.filter
      .call($('seance-checks').querySelectorAll('input'), function (cb) { return cb.checked; })
      .map(function (cb) { return parseInt(cb.value, 10); });
  }

  function start() {
    var seances = selectedSeances();
    if (!seances.length) { alert('Sélectionne au moins une séance.'); return; }

    var pool = QUESTIONS.filter(function (q) { return seances.indexOf(q.s) !== -1; });
    var nb = parseInt($('nb').value, 10);
    pool = shuffle(pool);
    if (nb > 0 && nb < pool.length) pool = pool.slice(0, nb);

    var shuffleOpts = $('shuffle-opts').checked;
    var items = pool.map(function (q) {
      var idx = q.o.map(function (_, i) { return i; });
      if (shuffleOpts) idx = shuffle(idx);
      return {
        s: q.s,
        q: q.q,
        e: q.e,
        opts: idx.map(function (i) { return q.o[i]; }),
        answer: idx.indexOf(q.a),
        given: null
      };
    });

    state = { items: items, i: 0, correct: 0, instant: $('instant').checked };

    $('setup').hidden = true;
    $('result').hidden = true;
    $('quiz').hidden = false;
    render();
  }

  function render() {
    var it = state.items[state.i];
    var n = state.items.length;

    $('progress').style.width = ((state.i / n) * 100) + '%';
    $('counter').textContent = 'Question ' + (state.i + 1) + ' / ' + n;
    $('tag').textContent = 'Séance ' + it.s;
    $('running').textContent = state.i > 0 ? (state.correct + ' bonne' + (state.correct > 1 ? 's' : '') + ' réponse' + (state.correct > 1 ? 's' : '')) : '';
    $('qtext').textContent = it.q;
    $('feedback').innerHTML = '';
    $('next').hidden = true;

    var box = $('options');
    box.innerHTML = '';
    it.opts.forEach(function (text, i) {
      var b = document.createElement('button');
      b.className = 'opt';
      b.type = 'button';
      b.innerHTML = '<span class="letter">' + LETTERS[i] + '</span>';
      b.appendChild(document.createTextNode(text));
      b.addEventListener('click', function () { answer(i); });
      box.appendChild(b);
    });
  }

  function answer(choice) {
    var it = state.items[state.i];
    if (it.given !== null) return;
    it.given = choice;

    var ok = choice === it.answer;
    if (ok) state.correct++;

    var buttons = $('options').querySelectorAll('.opt');
    Array.prototype.forEach.call(buttons, function (b, i) {
      b.disabled = true;
      if (state.instant) {
        if (i === it.answer) b.classList.add('good');
        else if (i === choice) b.classList.add('bad');
      } else if (i === choice) {
        b.style.borderColor = 'var(--accent)';
      }
    });

    if (state.instant) {
      var fb = document.createElement('div');
      fb.className = 'feedback ' + (ok ? 'good' : 'bad');
      fb.innerHTML = '<b>' + (ok ? '✓ Correct' : '✗ Faux — bonne réponse : ' + LETTERS[it.answer]) + '</b>';
      fb.appendChild(document.createTextNode(it.e));
      $('feedback').appendChild(fb);
    }

    $('next').hidden = false;
    $('next').textContent = (state.i === state.items.length - 1) ? 'Voir le résultat →' : 'Suivant →';
    $('next').focus();
  }

  function next() {
    if (state.i === state.items.length - 1) { finish(); return; }
    state.i++;
    render();
    window.scrollTo(0, 0);
  }

  function finish() {
    var n = state.items.length;
    var pct = Math.round((state.correct / n) * 100);

    $('quiz').hidden = true;
    $('result').hidden = false;

    $('score').textContent = state.correct + ' / ' + n;
    $('score-pct').textContent = pct + ' % de bonnes réponses';
    $('verdict').textContent =
      pct >= 85 ? 'Solide. Tu peux te concentrer sur les rares points ratés.' :
      pct >= 70 ? 'Bon niveau. Reprends les séances où tu as perdu des points.' :
      pct >= 50 ? 'À consolider : relis les fiches des séances les plus faibles.' :
                  'Reprends les fiches en entier avant de refaire un QCM.';

    // Score par séance
    var per = {};
    state.items.forEach(function (it) {
      if (!per[it.s]) per[it.s] = { ok: 0, n: 0 };
      per[it.s].n++;
      if (it.given === it.answer) per[it.s].ok++;
    });
    var html = '<h2>Par séance</h2><div class="scroll-x"><table><tr><th>Séance</th><th>Score</th><th>Fiche</th></tr>';
    Object.keys(per).sort().forEach(function (s) {
      var p = per[s];
      html += '<tr><td>Séance ' + s + '</td><td>' + p.ok + ' / ' + p.n +
              ' (' + Math.round(p.ok / p.n * 100) + ' %)</td>' +
              '<td><a href="seance' + s + '.html">relire →</a></td></tr>';
    });
    $('by-seance').innerHTML = html + '</table></div>';

    // Correction détaillée
    var rev = '';
    state.items.forEach(function (it, i) {
      var ok = it.given === it.answer;
      rev += '<div class="review-item">' +
             '<div class="q"><span class="mark ' + (ok ? 'good' : 'bad') + '">' + (ok ? '✓' : '✗') + '</span>' +
             (i + 1) + '. ' + escapeHtml(it.q) + '</div>' +
             '<div style="color:var(--muted);margin-top:4px">' +
             (ok ? '' : 'Ta réponse : ' + escapeHtml(it.opts[it.given]) + '<br>') +
             'Bonne réponse : <b style="color:var(--fg)">' + escapeHtml(it.opts[it.answer]) + '</b><br>' +
             escapeHtml(it.e) + ' <span class="pill" style="margin-left:6px">S' + it.s + '</span></div></div>';
    });
    $('review').innerHTML = rev;
    window.scrollTo(0, 0);
  }

  function escapeHtml(s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
  }

  $('start').addEventListener('click', start);
  $('again').addEventListener('click', function () {
    $('result').hidden = true;
    $('setup').hidden = false;
    window.scrollTo(0, 0);
  });
  $('next').addEventListener('click', next);
  $('abandon').addEventListener('click', function () {
    if (state && state.items.some(function (it) { return it.given !== null; })) finish();
    else { $('quiz').hidden = true; $('setup').hidden = false; }
  });

  // Raccourcis clavier : A/B/C/D pour répondre, Entrée/Espace pour continuer
  document.addEventListener('keydown', function (ev) {
    if ($('quiz').hidden) return;
    var k = ev.key.toUpperCase();
    var li = LETTERS.indexOf(k);
    var it = state.items[state.i];
    if (li !== -1 && li < it.opts.length && it.given === null) { answer(li); ev.preventDefault(); }
    else if ((ev.key === 'Enter' || ev.key === ' ') && it.given !== null) { next(); ev.preventDefault(); }
  });
})();
