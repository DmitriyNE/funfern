// Trunk's hooks into the module's download (the rust link's
// data-initializer in index.html), told to the page's startup progress,
// `window.funfernStartup`. Trunk counts the bytes as they arrive against the
// size it writes into the page; scripts/wasm-size.py makes that the shipped
// module's, which Trunk 0.22 takes before wasm-opt shrinks it.
export default function () {
  const startup = () => window.funfernStartup;
  return {
    onStart: () => startup()?.begin("download"),
    onProgress: ({ current, total }) => {
      startup()?.progress("download", current, total);
      // Trunk's last report is the whole; instantiating is the start's.
      if (total > 0 && current >= total) startup()?.begin("start");
    },
    onComplete: () => startup()?.begin("start"),
    // Trunk hands a failed load back as the module rather than throwing it,
    // so the page says so itself, as it did for the loader's rejection.
    onFailure: (reason) => window.funfernStopped?.(String(reason)),
  };
}
