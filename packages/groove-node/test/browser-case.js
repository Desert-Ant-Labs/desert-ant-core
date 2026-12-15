// Groove's case for the browser inference harness (js/test/browser/run.mjs).
const noLiteRt = () => performance.getEntriesByType("resource").map((e) => e.name)
  .filter((u) => /\.tflite(\?|$)|litert.*\.wasm(\?|$)/i.test(u));

export async function run({ Groove, SAMPLE_RATE }) {
  const t0 = performance.now();
  const groove = await Groove.load();
  const loadMs = Math.round(performance.now() - t0);
  try {
    // A click track at 120 BPM with an accent on every fourth beat, 20 s.
    const seconds = 20;
    const samples = new Float32Array(SAMPLE_RATE * seconds);
    const beat = SAMPLE_RATE / 2;
    for (let k = 0; k * beat < samples.length; k++) {
      const start = Math.round(k * beat);
      const gain = k % 4 === 0 ? 0.9 : 0.5;
      for (let n = 0; n < 400 && start + n < samples.length; n++) {
        samples[start + n] += gain * Math.exp(-n / 60) * Math.sin(2 * Math.PI * (k % 4 === 0 ? 1600 : 1000) * n / SAMPLE_RATE);
      }
    }
    const t1 = performance.now();
    const song = await groove.analyze(samples, SAMPLE_RATE);
    const inferMs = Math.round(performance.now() - t1);
    return {
      loadMs,
      inferMs,
      duration: song.duration,
      tempo: song.tempo,
      beats: song.beats.length,
      beatsOrdered: song.beats.every((b, i) => i === 0 || b.time > song.beats[i - 1].time),
      sectionsCover: song.sections.length > 0 && song.sections[0].start === 0
        && Math.abs(song.sections[song.sections.length - 1].end - song.duration) < 0.05,
      phase: song.position(10.25).phase,
      energy: song.energy.value(10, "overall"),
      fetchedLiteRt: noLiteRt(),
    };
  } finally {
    groove.dispose();
  }
}

export function check(result) {
  if (result.fetchedLiteRt.length) throw new Error(`fetched LiteRT: ${result.fetchedLiteRt.join(", ")}`);
  if (Math.abs(result.duration - 20) > 0.05) throw new Error(`duration ${result.duration}, expected 20`);
  if (Math.abs(result.tempo - 120) > 3) throw new Error(`tempo ${result.tempo}, expected 120`);
  if (result.beats < 30) throw new Error(`${result.beats} beats, expected about 40`);
  if (!result.beatsOrdered) throw new Error("beats are out of order");
  if (!result.sectionsCover) throw new Error("sections don't cover the song");
  if (!(result.phase >= 0 && result.phase < 1)) throw new Error(`phase ${result.phase} outside 0..1`);
  if (!(result.energy >= 0 && result.energy <= 1)) throw new Error(`energy ${result.energy} outside 0..1`);
}
