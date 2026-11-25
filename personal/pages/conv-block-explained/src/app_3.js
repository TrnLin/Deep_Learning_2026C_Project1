// ---------------------------------------------------------------- 6: questions and answers
const medVar = Float32Array.from(BN1.variance).sort()[16];
const storedAfter = n => Math.pow(0.99, n) + (1 - Math.pow(0.99, n)) * medVar; // stored variance after n batches, starting at 1
const QA = [
  { tag: "conv", q: "What does one 3×3 convolution compute?",
    short: "For every pixel it takes the 3×3 neighbourhood, multiplies it with nine learned weights and adds the nine products; a large result means the neighbourhood looks like the filter's pattern.",
    more: `The layer has 32 such filters, so it turns one 32×32 image into 32 maps of 32×32. In the first layer one output value costs 9 multiplications; in a later layer with C input maps it costs 9 × C, because the filter is 3×3×C.` },
  { tag: "conv", q: "What is the difference between a filter, a feature map and a channel?",
    short: "A filter (kernel) is the small block of weights; a feature map is what one filter produces when it has been slid over the whole image; a channel is one map in a stack of maps.",
    more: `Our first layer has 32 filters of size 3×3×1 and therefore outputs 32 feature maps: a tensor of shape 32×32×32 (height, width, channels). The number of filters of a layer is the number of channels of its output.` },
  { tag: "conv", q: "How many parameters does this convolution have?",
    short: "288: three by three weights, times 1 input map, times 32 filters, and no bias.",
    more: `In general: kernel height × kernel width × input channels × filters, plus one bias per filter if there is one. Conv 2 has 3 × 3 × 32 × 32 = 9,216. All five convolutions together have 138,528 of the network's ${fmt(DATA.total_params)} trained weights.` },
  { tag: "conv", q: "Why does the convolution have no bias (use_bias=False)?",
    short: "Because batch norm comes right after it and subtracts the mean, so any constant the convolution added would be removed again; batch norm's β does the job of the bias.",
    more: `Adding a bias c shifts every value of the map by c, and it shifts the mean by c too: (x + c) − (μ + c) = x − μ. The bias would be a parameter with no effect, so we leave it out. This is the usual way to write a Conv → BatchNorm block.` },
  { tag: "conv", q: "What does padding=\"same\" do, and what is the stride?",
    short: "It adds a border of one pixel of zeros around the map, so that the 3×3 window can be centred on every pixel and the output stays 32×32; the stride is 1, the window moves one pixel at a time.",
    more: `Output size = ⌊(n + 2p − k) / s⌋ + 1 = ⌊(32 + 2 − 3) / 1⌋ + 1 = 32. Without padding ("valid") every convolution would cut one pixel off each side: 30, then 28. We keep the size in the convolutions and shrink only in the max pooling layers.` },
  { tag: "conv", q: "Why 3×3 kernels and not larger ones?",
    short: "Two 3×3 convolutions in a row see a 5×5 area with 18 weights instead of 25 (per pair of input and output map), and have a ReLU in between, so they are cheaper and can express more.",
    more: `This block sees 3×3 pixels of the input; after the second block of the stage one output value depends on 5×5 pixels. The page "kernel size 3×3 vs 5×5" in the hub goes through the costs for our network.` },
  { tag: "conv", q: "Why a convolution and not a Dense layer?",
    short: "A convolution uses the same few weights at every position and looks only at neighbouring pixels, so it needs far fewer weights and finds a pattern wherever it occurs.",
    more: `A Dense layer from the 1,024 input pixels to the same 32,768 outputs would need 1,024 × 32,768 = 33.6 million weights; the convolution needs 288. In our experiments the plain MLP reached 75.6% validation accuracy and the width-16 version of this CNN 84.6% (three seeds each).` },
  { tag: "conv", q: "Is it really a convolution in the mathematical sense?",
    short: "Strictly it is a cross-correlation: Keras does not flip the kernel before sliding it.",
    more: `A true convolution mirrors the kernel in both directions first. For a learned kernel that makes no difference: the network would simply learn the mirrored weights. Everybody calls the layer a convolution anyway.` },
  { tag: "bn", q: "What does BatchNormalization compute?",
    short: "For each of the 32 maps separately: subtract the mean, divide by the standard deviation, then multiply by a learned γ and add a learned β.",
    more: `y = γ · (x − μ) / √(σ² + ε) + β, with ε = 0.001 in Keras so that the division is safe. After the first two steps the map is centred near 0 with a spread near 1; γ and β then let the network pick the scale and offset that work best.` },
  { tag: "bn", q: "What is different between training and prediction?",
    short: "In training the mean and variance come from the current batch; in prediction the layer uses stored averages that were collected during training.",
    more: `After every training batch: stored ← 0.99 · stored + 0.01 · batch value (momentum 0.99, the Keras default). Using stored values at prediction time makes the output of an image independent of the other images in the batch, and it works for a single image. This is why <code>model(x, training=False)</code> and <code>training=True</code> give different numbers.` },
  { tag: "bn", q: "How many parameters does BatchNorm have, and which are trained?",
    short: "Four numbers per filter: γ and β are trained by gradient descent, the stored mean and variance are not.",
    more: `For this block that is 2 × 32 = 64 trained and 2 × 32 = 64 "non-trainable" numbers. Non-trainable means they are updated by averaging, not by the optimiser. Over the whole network: 640 trained and 640 non-trainable, which is the "640" in the model summary.` },
  { tag: "bn", q: "Why does BatchNorm help training?",
    short: "It keeps the values in every layer on a similar scale while the weights change, so the gradients stay in a usable range and training is faster and less sensitive to the learning rate and the initial weights.",
    more: `The noise from using batch statistics also regularises a little. Why exactly it helps is still debated: the original paper spoke of "internal covariate shift", later studies found that it mainly makes the loss surface smoother. We did not train this model without BatchNorm, so we have no number of our own for its benefit.` },
  { tag: "bn", q: "Why BatchNorm before the ReLU and not after it?",
    short: "It is the order of the original paper and the one the book recommends: normalising first centres the values on the ReLU's threshold, and β then decides how much passes.",
    more: `It is also what makes the convolution's bias unnecessary. Putting BatchNorm after the activation works in practice too; we did not compare the two orders.` },
  { tag: "bn", q: "Why was validation accuracy stuck near 11% in the first three epochs?",
    short: "Most likely because of BatchNorm's stored statistics: validation uses them, and they start at mean 0 and variance 1 and approach the real values only slowly.",
    more: `Validation accuracy was 11%, 11%, 12%, 62%, 80% in epochs 1 to 5, while training accuracy (which uses batch statistics) was already 56% in epoch 1. One epoch is 147 batches. The typical variance in this block is ${medVar.toFixed(4)}, but the stored value starts at 1 and decays with 0.99 per batch: about ${storedAfter(147).toFixed(2)} after epoch 1, ${storedAfter(294).toFixed(3)} after epoch 2, ${storedAfter(441).toFixed(3)} after epoch 3, ${storedAfter(588).toFixed(4)} after epoch 4. Only from about epoch 4 on is it of the same size as the real value plus ε (0.001), and that is when validation accuracy jumps. This estimate uses the final variances as the target; we did not confirm the explanation with a separate experiment.` },
  { tag: "bn", q: "Can BatchNorm be removed once the model is trained?",
    short: "Yes: at prediction time it is y = a · x + b with fixed a and b per filter, and that can be merged into the convolution's kernel and bias.",
    more: `a = γ / σ and b = β − a · μ. Scale the filter's nine weights by a and use b as its bias. Section 3 does this for the selected filter and checks that the result is the same.` },
  { tag: "relu", q: "What is ReLU, and why do we need it?",
    short: "ReLU(x) = max(0, x): positive values pass, negative ones become 0. Without a non-linear step like this, the whole network would collapse into one linear formula.",
    more: `A convolution and a batch norm are both linear (multiply and add). A chain of linear steps is again one linear step, so five blocks could not do more than one. The ReLU between them makes each block bend the function a little more.` },
  { tag: "relu", q: "Why ReLU and not sigmoid or tanh?",
    short: "Its slope is exactly 1 for positive inputs, so the gradient is not shrunk on the way back through the layers; sigmoid's slope is at most 0.25.",
    more: `Five sigmoid layers multiply the gradient by at most 0.25⁵ ≈ 0.001 (vanishing gradient). ReLU is also cheaper to compute and gives sparse outputs. Sigmoid and softmax are still used at the output, where a probability is wanted.` },
  { tag: "relu", q: "What is a dead ReLU? Do we have any?",
    short: `A unit whose input is negative for every image: it always outputs 0, gets no gradient and can never recover. ${deadN ? `In this block ${deadN} of the 32 filters never fire on the 60 images in this page.` : "In this block none of the 32 filters is dead."}`,
    more: `Checked on the 60 validation images in this page: the least active filter (${lowF + 1}) is positive in ${pct(ACTIVE[lowF], 1)} of its values, the most active (${highF + 1}) in ${pct(ACTIVE[highF], 1)}. BatchNorm helps here: it keeps each map centred near the threshold, so a filter cannot easily drift to "always negative".` },
  { tag: "all", q: "What comes out of the block, and what happens to it next?",
    short: "A tensor of 32×32×32: for each of the 32 filters a map that says where, and how strongly, its pattern was found.",
    more: `That is 32,768 numbers, of which about ${pct(ACTIVE.reduce((a, b) => a + b, 0) / 32)} are non-zero. Block 2 reads all 32 maps with filters of 3×3×32 and combines these simple patterns into larger ones (5×5 pixels of the input). Then max pooling halves the map to 16×16.` },
];
const TAG = { conv: ["Convolution", "var(--k-conv)"], bn: ["Batch norm", "var(--k-bn)"], relu: ["ReLU", "var(--k-relu)"], all: ["Block", "var(--k-plain)"] };
$("#qa").innerHTML = QA.map(x => `<details class="qa"><summary><span class="q">${x.q}</span><span class="chip" style="border-color:${TAG[x.tag][1]}">${TAG[x.tag][0]}</span></summary>
  <div class="a"><p class="short">${x.short}</p><p>${x.more}</p></div></details>`).join("");
$("#qa-all").onclick = () => { const open = $$("#qa details").some(d => !d.open); $$("#qa details").forEach(d => { d.open = open; }); $("#qa-all").textContent = open ? "Close all" : "Open all"; };
$("#qa-one").onclick = () => {
  const all = $$("#qa details"), d = all[Math.floor(Math.random() * all.length)];
  all.forEach(x => { x.open = false; }); d.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "center" });
  d.style.outline = "2px solid " + MARK; setTimeout(() => { d.style.outline = ""; }, 1600);
};

// ---------------------------------------------------------------- start
(function start() {
  S.sample = PICK[2] >= 0 ? PICK[2] : 0; // a correctly read "c" (digit 3)
  computeSample();
  let best = 0, gap = 9; // a filter that the ReLU cuts roughly in half, so every step shows something
  for (let f = 0; f < 32; f++) { const g = Math.abs(STAT.pos[S.sample * 32 + f] / 1024 - 0.45); if (g < gap) { gap = g; best = f; } }
  S.f = best; computeFilter(); pickPixel(); renderAll();

  // the same check as src/test.js: image 0 against the sums Keras produced
  const x0 = image(0), c0 = Core.conv3x3(x0, 1, 32, 32, K1, 32), o0 = Core.bnRelu(c0, BN1), c2 = Core.conv3x3(o0.relu, 32, 32, 32, K2, 32);
  const sum = a => a.reduce((s, v) => s + v, 0);
  const worst = Math.max(...[["conv2d", c0], ["batch_normalization", o0.bn], ["re_lu", o0.relu], ["conv2d_1", c2]].map(([n, a]) => Math.abs(sum(a) - DATA.ref[n].sum) / Math.abs(DATA.ref[n].sum)));
  $("#f-run").textContent = DATA.run_id;
  $("#f-check").innerHTML = worst < 1e-5 ? `Checked on load against Keras (convolution, batch norm, ReLU and the next convolution of one image): largest relative difference ${worst.toExponential(1)}.`
    : `<b style="color:var(--bad)">Warning: the numbers on this page differ from Keras (relative difference ${worst.toExponential(1)}).</b>`;
  if (worst >= 1e-5) console.error("mismatch with Keras", worst);
})();

// For screenshots: #bn=0..4 opens the page on that batch norm step.
if (/^#bn=[0-4]$/.test(location.hash)) goBN(+location.hash.slice(4), false);
// Headless test of the interactions (open with #selftest): every control is used once; errors end up in the title.
if (location.hash === "#selftest") {
  try {
    const log = [];
    const ev = (el, type, x = 0.5, y = 0.5) => { const b = el.getBoundingClientRect(); el.dispatchEvent(new MouseEvent(type, { bubbles: true, clientX: b.left + b.width * x, clientY: b.top + b.height * y })); };
    $$("#thumbs button").forEach(b => b.click());
    $$("#fgrid button").forEach(b => b.click());
    setSample(PICK[4]); setFilter(7);
    $$("#flow .map").forEach(m => { ev(m, "mousemove", 0.3, 0.6); ev(m, "click", 0.3, 0.6); ev(m, "mouseleave"); });
    log.push("pin " + S.px);
    ev($("#c-in"), "mousemove", 0.01, 0.01); log.push("corner " + P() + " sum " + $("#c-sum").textContent + " pads " + $$("#c-patch .pad0").length);
    ev($("#c-in"), "mouseleave"); ev($("#c-out"), "click", 0.99, 0.99); log.push("out " + S.px);
    $$("#k-presets button").forEach(b => { b.click(); }); $$("#k-input button").forEach(b => b.click());
    const cell = $("#kedit span"); cell.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowUp", bubbles: true })); cell.dispatchEvent(new MouseEvent("dblclick", { bubbles: true }));
    log.push("kernel " + KL.preset + " " + Array.from(KL.k).map(v => v.toFixed(2)).join(","));
    $$("#ps-pad button, #ps-stride button").forEach(b => { b.click(); log.push("ps " + $("#ps-formula").textContent.split("= ").pop()); });
    $$("#ch-layer button").forEach(b => b.click());
    $$("#bn-steps button").forEach(b => b.click());
    $("#bn-g").value = 2; $("#bn-g").dispatchEvent(new Event("input")); $("#bn-b").value = 1; $("#bn-b").dispatchEvent(new Event("input"));
    log.push("override " + gam() + " " + bet() + " relu0 " + $("#relu-pct").textContent);
    $("#trace-reset").click(); log.push("reset " + changed());
    $$("#bd-n button").forEach(b => b.click()); $("#bd-draw").click(); $("#bd-draw10").click(); $("#bd-clear").click(); $("#bd-draw").click();
    $$("#bn-all .fbar")[3].dispatchEvent(new MouseEvent("click", { bubbles: true })); log.push("filter " + S.f);
    $$("#relu-filters .fbar")[9].dispatchEvent(new MouseEvent("click", { bubbles: true })); log.push("filter " + S.f);
    $$("#toy-act button").forEach(b => b.click()); $("#toy-1").value = -1; $("#toy-1").dispatchEvent(new Event("input"));
    $$("#act-kind button").forEach(b => b.click()); ev($("#act"), "mousemove", 0.8, 0.5);
    $("#qa-all").click(); log.push("qa open " + $$("#qa details[open]").length + "/" + QA.length);
    $("#c-slide").click(); $("#bn-play").click();
    document.title = "SELFTEST OK | " + log.join(" | ");
  } catch (e) { document.title = "SELFTEST FAILED: " + e.message + " @ " + (e.stack || "").split("\n")[1]; }
}
