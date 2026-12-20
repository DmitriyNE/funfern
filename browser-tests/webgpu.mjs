// The Chromium flags for the WebGPU a browser run uses: the tests'
// configuration (playwright.config.mjs) and the scripts that drive a bundle
// themselves (scripts/record-pipelines.mjs) launch the same browser.
//
// The WebGPU the browser runs on: the machine's GPU, or `FUNFERN_WEBGPU=swiftshader`
// on a Linux machine without one, as CI's runner is - Chromium's bundled
// software Vulkan, SwiftShader, as the page's adapter and as the compositor's
// Vulkan too. With the compositor on anything else the canvas's swap chain finds
// no shared image both sides can use, Chromium drops the page's WebGPU, and the
// app's device is lost as it starts ("A valid external Instance reference no
// longer exists"). Chromium offers no other software adapter: Dawn finds Mesa's
// lavapipe, but Chromium blocklists every CPU adapter save SwiftShader.
export function webGpuArgs(env = process.env) {
  const webGpu = env.FUNFERN_WEBGPU ?? "native";
  if (!["native", "swiftshader"].includes(webGpu)) {
    throw new Error(`FUNFERN_WEBGPU is native or swiftshader, not ${webGpu}`);
  }
  const args = ["--enable-unsafe-webgpu"];
  if (webGpu === "swiftshader") {
    args.push(
      "--use-webgpu-adapter=swiftshader",
      "--enable-unsafe-swiftshader",
      "--enable-features=Vulkan",
      "--use-vulkan=swiftshader",
      "--use-angle=swiftshader",
    );
  } else if (process.platform === "linux") {
    args.push("--enable-features=Vulkan", "--use-angle=vulkan", "--disable-vulkan-surface");
  }
  // More flags for a run that needs them, space-separated.
  args.push(...(env.FUNFERN_CHROMIUM_ARGS ?? "").split(" ").filter(Boolean));
  return args;
}
