// Live preview of AyVAE Decode (ComfyUI-Steppe). The server (ayvae_nodes.LivePreview) sends "steppe.ayvae.preview"
// messages: "start" (display size), "base" (the fast preview decode), "tile" (a display rectangle of the real decode)
// and "done".
//
// When the decode is done, the server also saves the full resolution result to ComfyUI's temp folder ("full"); once
// the animation has settled the node crossfades to it, so zooming in shows full detail (as for a saved image).
//
// The view is a gradual blur that moves down the image as it decodes. Tiles of every column arrive top to bottom, so
// the decoded area is the part above a per-column frontier. Above the (horizontally smoothed, smoothly animated)
// frontier the decoded image is shown; below it the preview decode, blurred more and more with the distance from the
// frontier: a stack of pre-blurred copies mixed by gradient masks (as CSS "gradual blur" stacks backdrop filters).
//
// Classic graph: the view is drawn into the graph canvas by a custom widget (no DOM element, as rgthree's Image
// Comparer), so zooming, panning, dragging and resizing work over the preview like anywhere else on the node.
// Nodes 2.0 (Vue nodes, DOM based): a DOM widget shows a copy of the view and lets the pointer events through.

const { app } = window.comfyAPI.app;
const { api } = window.comfyAPI.api;

const NODE_NAME = "SteppeAyVAEDecode";
const EVENT = "steppe.ayvae.preview";
const MAX_BLUR = 0.016; // strongest blur radius, relative to the long display side
const LEVELS = [0, 0.1, 0.3, 0.6, 1]; // blur radii of the stack, relative to MAX_BLUR
const GRADIENT = 0.22; // height of the gradual blur zone below the frontier, relative to the display height
const SHARP_EDGE = 0.04; // decoded image -> preview decode transition, relative to GRADIENT
const SMOOTHING = 0.04; // horizontal smoothing of the frontier, relative to the display width
const MIN_TAU = 0.18; // seconds: time constant of the frontier motion, adapted to the tile rate...
const MAX_TAU = 1.5; // ...within these bounds
const SMALL_SIDE = 2048; // copy of the full image used while it is shown at most this large on screen
const FADE_MS = 450; // crossfade from the animated view to the full resolution image
const SWEEP_SECONDS = 1.1; // the frontier crosses the whole image in no less than this
const MASK_SCALE = 4; // masks are smooth: one mask pixel per 4x4 display pixels
const STRIP = 256; // samples of the mask profiles
const MIN_HEIGHT = 96;
const MAX_INITIAL_HEIGHT = 512;
const MARGIN = 6;
const LABEL_HEIGHT = 18; // the resolution text under the image (as on Load Image)

const vueMode = () => Boolean(window.LiteGraph?.vueNodesMode);

// the checkerboard under transparent images (graph units / CSS pixels)
const CHECKER_CELL = 8;
const CHECKER_LIGHT = "#9a9a9a";
const CHECKER_DARK = "#6a6a6a";
const CHECKER_CSS = `repeating-conic-gradient(${CHECKER_DARK} 0 25%, ${CHECKER_LIGHT} 0 50%) 0 0 / ${2 * CHECKER_CELL}px ${2 * CHECKER_CELL}px`;

const supportsFilter = typeof document.createElement("canvas").getContext("2d").filter === "string";

function makeCanvas(width, height) {
    const canvas = document.createElement("canvas");
    canvas.width = Math.max(1, Math.ceil(width));
    canvas.height = Math.max(1, Math.ceil(height));
    return canvas;
}

async function loadImage(source) {
    const image = new Image();
    image.src = source;
    await image.decode();
    return image;
}

/** copy of a large image with the long side SMALL_SIDE, or null if the image is small enough itself */
async function makeSmallCopy(image) {
    const side = Math.max(image.naturalWidth, image.naturalHeight);
    if (side <= 2 * SMALL_SIDE) return null;
    const width = Math.max(1, Math.round((image.naturalWidth * SMALL_SIDE) / side));
    const height = Math.max(1, Math.round((image.naturalHeight * SMALL_SIDE) / side));
    try {
        return await createImageBitmap(image, { resizeWidth: width, resizeHeight: height, resizeQuality: "high" });
    } catch {
        const canvas = makeCanvas(width, height);
        const context = canvas.getContext("2d");
        context.imageSmoothingQuality = "high";
        context.drawImage(image, 0, 0, width, height);
        return canvas;
    }
}

function clamp01(value) {
    return Math.min(1, Math.max(0, value));
}

/** blurred copy of an image; the borders are extended first, so the blur does not fade or sharpen at the edges */
function blurImage(image, width, height, radius) {
    const result = makeCanvas(width, height);
    const context = result.getContext("2d");
    if (radius <= 0) {
        context.drawImage(image, 0, 0, width, height);
        return result;
    }
    if (!supportsFilter) {
        const scale = Math.max(1, radius * 1.5);
        const small = makeCanvas(width / scale, height / scale);
        small.getContext("2d").drawImage(image, 0, 0, small.width, small.height);
        context.imageSmoothingQuality = "high";
        context.drawImage(small, 0, 0, width, height);
        return result;
    }
    const pad = Math.ceil(radius * 3);
    const padded = makeCanvas(width + 2 * pad, height + 2 * pad);
    const p = padded.getContext("2d");
    p.drawImage(image, pad, pad, width, height);
    // stretch the outermost rows and columns (and corners) into the padding
    p.drawImage(padded, pad, pad, 1, height, 0, pad, pad, height);
    p.drawImage(padded, pad + width - 1, pad, 1, height, pad + width, pad, pad, height);
    p.drawImage(padded, 0, pad, width + 2 * pad, 1, 0, 0, width + 2 * pad, pad);
    p.drawImage(padded, 0, pad + height - 1, width + 2 * pad, 1, 0, pad + height, width + 2 * pad, pad);
    context.filter = `blur(${radius}px)`;
    context.drawImage(padded, -pad, -pad);
    return result;
}

/** 1 x STRIP canvas: white with the mask value as alpha, over the distance 0...GRADIENT below the frontier */
function makeStrip(profile) {
    const strip = makeCanvas(1, STRIP);
    const context = strip.getContext("2d");
    const pixels = context.createImageData(1, STRIP);
    for (let i = 0; i < STRIP; i++) {
        pixels.data.set([255, 255, 255, Math.round(255 * clamp01(profile((i + 0.5) / STRIP)))], 4 * i);
    }
    context.putImageData(pixels, 0, 0);
    return strip;
}

/** blur radius (relative to MAX_BLUR) at the relative distance t = 0...1 below the frontier */
function blurProfile(t) {
    t = clamp01(t);
    return t * t * (3 - 2 * t);
}

// mask of level k (0 = unblurred preview decode): 1 where the wanted blur is at most LEVELS[k], fading out linearly in
// radius towards LEVELS[k + 1]; mixing the levels from the most blurred one gives a continuous blur gradient
const LEVEL_STRIPS = LEVELS.slice(0, -1).map((radius, k) =>
    makeStrip((t) => (LEVELS[k + 1] - blurProfile(t)) / (LEVELS[k + 1] - radius)),
);
const SHARP_STRIP = makeStrip((t) => 1 - t / SHARP_EDGE);

class LivePreview {
    constructor(node) {
        this.node = node;
        this.run = null;
        this.aspect = 0;
        this.view = null; // the composed image shown in the node
        this.frame = null;
        // Nodes 2.0 display
        this.element = document.createElement("div");
        // the width follows the node, the height the image aspect (the layout of Nodes 2.0 sizes widgets by content)
        this.element.style.cssText = "width:100%;display:none;pointer-events:none";
        const frame = document.createElement("div");
        frame.style.cssText = "position:relative;width:100%;pointer-events:none";
        this.display = document.createElement("canvas");
        this.display.style.cssText =
            "width:100%;height:auto;max-height:1024px;object-fit:contain;display:block;pointer-events:none";
        this.fullElement = document.createElement("img");
        this.fullElement.style.cssText =
            "position:absolute;inset:0;width:100%;height:100%;object-fit:contain;opacity:0;pointer-events:none";
        frame.append(this.display, this.fullElement);
        this.label = document.createElement("div");
        this.label.style.cssText =
            "text-align:center;font-size:12px;line-height:18px;opacity:0.7;white-space:nowrap;pointer-events:none";
        this.element.append(frame, this.label);
        this.full = null; // the full resolution result
        this.fadeStart = null;
        this.fadeDone = false;
        this.queue = Promise.resolve(); // messages are applied in order (image decoding is asynchronous)
    }

    handle(detail) {
        if (detail.kind === "start") this.run = detail.run;
        if (detail.run !== this.run) return;
        if (detail.kind === "full") {
            // loads beside the message queue: a large image must not hold back the end of the animation
            const query = new URLSearchParams({ filename: detail.filename, subfolder: detail.subfolder, type: detail.type });
            loadImage(api.apiURL(`/view?${query}`))
                .then(async (image) => {
                    if (detail.run !== this.run) return;
                    // the smaller copy for zoomed-out drawing is resized off the main thread before the fade
                    const small = await makeSmallCopy(image);
                    if (detail.run !== this.run) return;
                    this.full = image;
                    this.fullSmall = small;
                    this.maybeFade();
                })
                .catch((error) => console.warn("AyVAE live preview: full resolution image:", error));
            return;
        }
        const image = detail.image ? loadImage(detail.image) : Promise.resolve(null);
        this.queue = this.queue
            .then(() => image)
            .then((image) => {
                if (detail.run !== this.run) return;
                if (detail.kind === "start") this.start(detail);
                else if (detail.kind === "base") this.base(image);
                else if (detail.kind === "tile") this.tile(detail, image);
                else if (detail.kind === "done") this.done(detail);
            })
            .catch((error) => console.warn("AyVAE live preview:", error));
    }

    start(detail) {
        const width = (this.width = detail.width);
        const height = (this.height = detail.height);
        this.alpha = detail.alpha;
        this.labelText = `${detail.image_width ?? width} × ${detail.image_height ?? height}`;
        this.label.textContent = this.labelText;
        this.full = null;
        this.fullSmall = null;
        this.fadeLayer = null;
        this.fadeStart = null;
        this.fadeDone = false;
        // Nodes 2.0: opaque layers (checkerboard backgrounds), so the opacity crossfade is an exact blend
        this.display.style.background = detail.alpha ? CHECKER_CSS : "none";
        this.fullElement.style.background = detail.alpha ? CHECKER_CSS : "none";
        this.fullElement.style.transition = "none";
        this.fullElement.style.opacity = "0";
        this.fullElement.removeAttribute("src");
        this.gradient = Math.max(8, height * GRADIENT);
        this.sharp = makeCanvas(width, height);
        this.setScale(1);
        this.levels = null;
        this.mask = makeCanvas(width / MASK_SCALE, height / MASK_SCALE);
        this.columns = this.mask.width;
        this.decoded = new Float32Array(width); // decoded rows per display column
        this.target = new Float32Array(this.columns).fill(-this.gradient);
        this.frontier = new Float32Array(this.columns).fill(-this.gradient);
        this.tau = MIN_TAU;
        this.lastTile = null;
        this.finished = false;
        this.final = false;
        this.lastTime = null;
        const firstRun = this.aspect === 0;
        this.aspect = height / width;
        if (firstRun) this.fitNode();
        this.schedule();
    }

    fitNode() {
        const node = this.node;
        const wanted = Math.min(MAX_INITIAL_HEIGHT, Math.max(MIN_HEIGHT, (node.size[0] - 2 * MARGIN) * this.aspect));
        const size = node.computeSize();
        node.setSize([node.size[0], Math.max(node.size[1], size[1] + wanted + LABEL_HEIGHT - MIN_HEIGHT)]);
        node.setDirtyCanvas(true, true);
    }

    base(image) {
        const radius = this.width && Math.max(this.width, this.height) * MAX_BLUR;
        this.levels = LEVELS.map((level) => blurImage(image, this.width, this.height, level * radius));
        // where no tile has arrived yet the decoded layer is the preview decode
        this.sharp.getContext("2d").drawImage(this.levels[0], 0, 0);
        this.schedule();
    }

    tile(detail, image) {
        const { left, top } = detail;
        const sharp = this.sharp.getContext("2d");
        sharp.clearRect(left, top, image.width, image.height);
        sharp.drawImage(image, left, top);
        const bottom = top + image.height;
        for (let x = left; x < left + image.width; x++) this.decoded[x] = Math.max(this.decoded[x], bottom);
        // the frontier moves about as fast as the tiles arrive
        const now = performance.now() / 1000;
        if (this.lastTile !== null) {
            const interval = now - this.lastTile;
            this.tau = Math.min(MAX_TAU, Math.max(MIN_TAU, 0.7 * this.tau + 0.3 * interval * 1.5));
        }
        this.lastTile = now;
        this.updateTarget();
        this.schedule();
    }

    done(detail) {
        if (!detail.completed) return;
        this.finished = true;
        this.tau = MIN_TAU * 1.5;
        this.target.fill(this.height + this.gradient * 1.05);
        this.schedule();
    }

    updateTarget() {
        // per mask column: box-smoothed decoded rows (the frontier has steps at tile borders)
        const radius = Math.max(1, Math.round((this.width * SMOOTHING) / MASK_SCALE));
        const columns = this.columns;
        const raw = new Float32Array(columns);
        for (let c = 0; c < columns; c++) {
            let low = Infinity;
            for (let x = c * MASK_SCALE; x < Math.min(this.width, (c + 1) * MASK_SCALE); x++) low = Math.min(low, this.decoded[x]);
            raw[c] = low;
        }
        for (let c = 0; c < columns; c++) {
            let sum = 0;
            for (let k = -radius; k <= radius; k++) sum += raw[Math.min(columns - 1, Math.max(0, c + k))];
            const rows = sum / (2 * radius + 1);
            this.target[c] = Math.max(this.target[c], rows > 0 ? rows : -this.gradient);
        }
    }

    schedule() {
        if (this.frame === null) {
            this.frame = requestAnimationFrame((now) => {
                this.frame = null;
                this.animate(now / 1000);
            });
        }
    }

    animate(now) {
        if (!this.width) return;
        const step = this.lastTime === null ? 1 / 60 : Math.min(0.1, now - this.lastTime);
        this.lastTime = now;
        const blend = 1 - Math.exp(-step / this.tau);
        const maxStep = (step * (this.height + 2 * this.gradient)) / SWEEP_SECONDS;
        let moving = false;
        for (let c = 0; c < this.columns; c++) {
            const gap = this.target[c] - this.frontier[c];
            if (gap > 0.25) {
                this.frontier[c] = Math.min(this.target[c], this.frontier[c] + Math.min(gap * blend, maxStep) + 0.25);
                moving = true;
            } else {
                this.frontier[c] = this.target[c];
            }
        }
        this.final = this.finished && !moving;
        if (vueMode()) {
            // the DOM view is not redrawn on zoom: the finished image is kept at full resolution
            if (this.final) {
                if (this.scale !== 1) this.setScale(1);
            } else {
                this.fitScale(this.element.clientWidth / this.width);
            }
        }
        this.compose();
        if (vueMode()) this.showInElement();
        this.node.setDirtyCanvas(true, false);
        if (moving) this.schedule();
        else this.lastTime = null;
        this.maybeFade();
    }

    maybeFade() {
        if (!this.full || !this.final || this.fadeStart !== null) return;
        this.fadeStart = performance.now();
        // Nodes 2.0: CSS transition of the image over the view
        const element = this.fullElement;
        element.src = this.full.src;
        element.style.transition = `opacity ${FADE_MS}ms ease-in-out`;
        requestAnimationFrame(() => {
            if (this.full) element.style.opacity = "1";
        });
        // graph canvas: redraw until the fade is over
        const step = (now) => {
            this.node.setDirtyCanvas(true, false);
            if (now - this.fadeStart < FADE_MS) requestAnimationFrame(step);
            else this.endFade();
        };
        requestAnimationFrame(step);
    }

    fadeAmount() {
        if (this.fadeDone) return 1;
        if (this.fadeStart === null) return 0;
        const t = clamp01((performance.now() - this.fadeStart) / FADE_MS);
        return t * t * (3 - 2 * t);
    }

    endFade() {
        if (this.fadeDone || !this.full) return;
        this.fadeDone = true;
        // the full image replaces the animation: free its buffers (rebuilt by the next "start")
        this.levels = null;
        this.sharp = null;
        this.scratch = null;
        this.mask = null;
        this.view = null;
        this.fadeLayer = null;
        this.node.setDirtyCanvas(true, false);
    }

    drawMask(strip) {
        // 1 above the frontier, the strip profile below it, 0 further down
        const context = this.mask.getContext("2d");
        context.clearRect(0, 0, this.mask.width, this.mask.height);
        context.fillStyle = "#fff";
        const length = this.gradient / MASK_SCALE;
        for (let c = 0; c < this.columns; c++) {
            const y = this.frontier[c] / MASK_SCALE;
            if (y > 0) context.fillRect(c, 0, 1, y);
            context.drawImage(strip, c, y, 1, length);
        }
        return this.mask;
    }

    fitScale(displayScale) {
        // compose at about the resolution on screen
        if (!(displayScale > 0)) return false;
        const onScreen = displayScale * (app.canvas?.ds?.scale ?? 1) * (window.devicePixelRatio || 1);
        const wanted = onScreen > 0.5 ? 1 : onScreen > 0.25 ? 0.5 : 0.25; // never below the screen resolution
        if (wanted === this.scale) return false;
        this.setScale(wanted);
        return true;
    }

    showInElement() {
        const display = this.display;
        if (display.width !== this.view.width || display.height !== this.view.height) {
            display.width = this.view.width;
            display.height = this.view.height;
        }
        const context = display.getContext("2d");
        context.clearRect(0, 0, display.width, display.height);
        context.drawImage(this.view, 0, 0);
        this.element.style.display = "block";
        // the Nodes 2.0 widget wrappers stop pointer events (for interactive widgets); the preview is not interactive,
        // so let the events through to the widget row, where dragging the node and zooming work as on a label
        for (let parent = this.element.parentElement; parent && !parent.classList.contains("lg-node-widget"); parent = parent.parentElement) {
            if (parent.style.pointerEvents !== "none") parent.style.pointerEvents = "none";
            if (parent.hasAttribute("data-node-id")) break;
        }
    }

    setScale(scale) {
        // the view is composed at the displayed resolution (1, 1/2 or 1/4 of the display image)
        this.scale = scale;
        this.view = makeCanvas(this.width * scale, this.height * scale);
        this.scratch = makeCanvas(this.width * scale, this.height * scale);
    }

    put(context, image, top, bottom) {
        // rows top...bottom (display pixels) of a full size image into a view sized canvas
        const { width, scale } = this;
        const sourceScale = image.width / width;
        context.drawImage(
            image, 0, top * sourceScale, image.width, (bottom - top) * sourceScale,
            0, top * scale, width * scale, (bottom - top) * scale,
        );
    }

    mix(context, layer, mask, top, bottom) {
        // rows top...bottom: context = context * (1 - mask) + layer * mask, premultiplied (right for transparency too)
        const scale = this.scale;
        const scratch = this.scratch.getContext("2d");
        scratch.clearRect(0, top * scale, this.scratch.width, (bottom - top) * scale);
        this.put(scratch, layer, top, bottom);
        scratch.globalCompositeOperation = "destination-in";
        this.put(scratch, mask, top, bottom);
        scratch.globalCompositeOperation = "source-over";
        context.globalCompositeOperation = "destination-out";
        this.put(context, mask, top, bottom);
        context.globalCompositeOperation = "lighter";
        const y = top * scale;
        const rows = (bottom - top) * scale;
        context.drawImage(this.scratch, 0, y, this.scratch.width, rows, 0, y, this.scratch.width, rows);
        context.globalCompositeOperation = "source-over";
    }

    compose() {
        const context = this.view.getContext("2d");
        const { height } = this;
        context.clearRect(0, 0, this.view.width, this.view.height);
        if (this.final || !this.levels) {
            this.put(context, this.sharp, 0, height);
            return;
        }
        // only the band of the blur gradient needs mixing: above it the decoded image, below the most blurred level
        let highest = Infinity;
        let lowest = -Infinity;
        for (const row of this.frontier) {
            highest = Math.min(highest, row);
            lowest = Math.max(lowest, row);
        }
        const top = Math.min(height, Math.max(0, Math.floor(highest / MASK_SCALE) * MASK_SCALE));
        const bottom = Math.min(height, Math.max(top, Math.ceil((lowest + this.gradient) / MASK_SCALE) * MASK_SCALE));
        const blurred = this.levels[this.levels.length - 1];
        if (top > 0) this.put(context, this.sharp, 0, top);
        if (bottom < height) this.put(context, blurred, bottom, height);
        if (bottom <= top) return;
        this.put(context, blurred, top, bottom);
        for (let k = this.levels.length - 2; k >= 0; k--) {
            this.mix(context, this.levels[k], this.drawMask(LEVEL_STRIPS[k]), top, bottom);
        }
        this.mix(context, this.sharp, this.drawMask(SHARP_STRIP), top, bottom);
    }

    drawCheckerboard(ctx, x, y, width, height) {
        const cell = CHECKER_CELL;
        ctx.save();
        ctx.beginPath();
        ctx.rect(x, y, width, height);
        ctx.clip();
        ctx.fillStyle = CHECKER_LIGHT;
        ctx.fillRect(x, y, width, height);
        ctx.fillStyle = CHECKER_DARK;
        for (let row = 0; row * cell < height; row++) {
            for (let column = row % 2; column * cell < width; column += 2) {
                ctx.fillRect(x + column * cell, y + row * cell, cell, cell);
            }
        }
        ctx.restore();
    }

    makeFadeLayer(full, width, height, pixels) {
        // the full image over the checkerboard at the size on screen (built once per fade and size)
        const scale = Math.min(pixels, 4096 / Math.max(width, height));
        const key = `${Math.round(width * scale)}x${Math.round(height * scale)}`;
        if (this.fadeLayer?.key !== key) {
            const canvas = makeCanvas(width * scale, height * scale);
            const context = canvas.getContext("2d");
            context.scale(scale, scale);
            this.drawCheckerboard(context, 0, 0, width, height);
            context.imageSmoothingQuality = "high";
            context.drawImage(full, 0, 0, width, height);
            this.fadeLayer = { key, canvas };
        }
        return this.fadeLayer.canvas;
    }

    /** draws the view fitted into the free node area below y (graph coordinates of the node) */
    draw(ctx, node, widgetWidth, y) {
        if (vueMode() || !(this.fadeDone || (this.view && this.levels))) return;
        // only the graph canvas: other surfaces (e.g. the selection side panel) render widgets into their own canvas
        // and overwrite the widget's width and y, so the node width is taken from the node itself
        if (app.canvas?.canvas && ctx.canvas !== app.canvas.canvas) return;
        const width = node.size[0];
        const areaWidth = width - 2 * MARGIN;
        const areaHeight = node.size[1] - y - MARGIN - LABEL_HEIGHT;
        if (areaWidth <= 0 || areaHeight <= 0) return;
        const scale = Math.min(areaWidth / this.width, areaHeight / this.height);
        const drawWidth = this.width * scale;
        const drawHeight = this.height * scale;
        const x = (width - drawWidth) / 2;
        const top = y + (areaHeight - drawHeight) / 2;
        if (this.alpha) this.drawCheckerboard(ctx, x, top, drawWidth, drawHeight);
        ctx.save();
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = "high";
        const fade = this.fadeAmount();
        if (fade < 1) {
            if (this.fitScale(scale)) this.compose();
            ctx.drawImage(this.view, x, top, drawWidth, drawHeight);
        }
        // the full image over the view: an exact crossfade for opaque images
        if (fade > 0) {
            const pixels = (app.canvas?.ds?.scale ?? 1) * (window.devicePixelRatio || 1);
            const small = this.fullSmall && drawWidth * pixels <= this.fullSmall.width;
            const full = small ? this.fullSmall : this.full;
            if (fade < 1 && this.alpha) {
                // transparent image: blend two opaque layers (each over the checkerboard), else the semi-transparent
                // pixels are counted twice during the fade
                ctx.globalAlpha = fade;
                ctx.drawImage(this.makeFadeLayer(full, drawWidth, drawHeight, pixels), x, top, drawWidth, drawHeight);
            } else {
                ctx.globalAlpha = fade;
                ctx.drawImage(full, x, top, drawWidth, drawHeight);
            }
        }
        ctx.restore();
        // the resolution under the image
        ctx.save();
        ctx.font = `12px ${window.LiteGraph?.NODE_FONT ?? "Arial"}, sans-serif`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = window.LiteGraph?.NODE_TEXT_COLOR ?? "#aaa";
        ctx.globalAlpha = 0.8;
        ctx.fillText(this.labelText, width / 2, top + drawHeight + LABEL_HEIGHT / 2);
        ctx.restore();
    }
}

app.registerExtension({
    name: "Steppe.AyVAE.LivePreview",
    async beforeRegisterNodeDef(nodeType, nodeData) {
        if (nodeData?.name !== NODE_NAME) return;
        const onNodeCreated = nodeType.prototype.onNodeCreated;
        nodeType.prototype.onNodeCreated = function () {
            const result = onNodeCreated?.apply(this, arguments);
            const preview = new LivePreview(this);
            this.steppePreview = preview;
            const shown = (vue) => preview.aspect > 0 && vueMode() === vue;
            this.addCustomWidget({
                name: "live_preview",
                type: "steppe_ayvae_preview",
                value: "",
                // the graph canvas only (not Nodes 2.0, not the side panel)
                options: { serialize: false, surfaces: { canvas: "shown", vueNode: "never", panel: "never" } },
                serialize: false,
                draw: (ctx, node, width, y) => preview.draw(ctx, node, width, y),
                computeSize: (width) => [width, shown(false) ? MIN_HEIGHT : 0],
            });
            this.addDOMWidget("live_preview_dom", "STEPPE_AYVAE_PREVIEW", preview.element, {
                serialize: false,
                surfaces: { canvas: "never", vueNode: "shown", panel: "never" },
                hideOnZoom: false,
                getMinHeight: () => (shown(true) ? MIN_HEIGHT : 0),
                getMaxHeight: () => (shown(true) ? undefined : 0),
            });
            // execution ids of nodes in subgraphs are paths ("12:5"); the node itself only knows its local id
            const handler = (event) => {
                const target = String(event.detail?.node ?? "").split(":").pop();
                if (target === String(this.id)) preview.handle(event.detail);
            };
            api.addEventListener(EVENT, handler);
            const onRemoved = this.onRemoved;
            this.onRemoved = function () {
                api.removeEventListener(EVENT, handler);
                return onRemoved?.apply(this, arguments);
            };
            return result;
        };
    },
});
