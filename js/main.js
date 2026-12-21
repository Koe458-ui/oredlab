setupMenu()
setupDialogs()
setupModels()
setupPlanet()

function setupMenu() {
  const toggle = document.querySelector('.toggle')
  const header = document.querySelector('header')
  if (!toggle || !header) return

  const expanded = () => toggle.getAttribute('aria-expanded') === 'true'
  const setMenu = open => toggle.setAttribute('aria-expanded', String(open))

  toggle.addEventListener('click', () => setMenu(!expanded()))

  document.addEventListener('click', event => {
    if (!expanded()) return
    const panel = event.target.closest('[data-panel]')
    if (panel || !header.contains(event.target)) {
      setMenu(false)
      if (panel) toggle.focus()
    }
  }, true)

  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && expanded()) {
      setMenu(false)
      toggle.focus()
    }
  })

  header.addEventListener('focusout', event => {
    if (event.relatedTarget && !header.contains(event.relatedTarget)) {
      setMenu(false)
    }
  })

  new ResizeObserver(() => {
    if (expanded() && !toggle.offsetWidth) setMenu(false)
  }).observe(toggle)
}

function setupDialogs() {
  for (const button of document.querySelectorAll('[data-panel]')) {
    const dialog = document.getElementById(button.dataset.panel)
    button.addEventListener('click', () => dialog.showModal())
  }

  for (const link of document.querySelectorAll('dialog a[href^="#"]')) {
    link.addEventListener('click', () => link.closest('dialog').close())
  }
}

function setupModels() {
  const preview = document.getElementById('model-preview')
  const symbol = document.getElementById('model-symbol')
  const modelName = document.getElementById('model-name')

  document.querySelector('.model-grid')?.addEventListener('click', event => {
    const card = event.target.closest('.model-box')
    if (!card) return

    symbol.src = card.querySelector('img').src
    modelName.textContent = card.querySelector('span').textContent
    preview.showModal()
  })
}

function setupPlanet() {
  const globe = document.getElementById('planet')
  const context = globe?.getContext('2d')
  if (!context) return

  const direction = [-1, -0.42, 0.27]
  const [lx, ly, lz] = direction.map(n => n / Math.hypot(...direction))

  const settings = {
    seed: 5481,
    resolution: 768,
    buildBudgetMs: 6,
    rotationSeconds: 210,
    waterCycles: 25,
    framesPerSecond: 30,
    turbulence: 0.24,
    ocean: [1, 35, 69],
    current: [4, 175, 182],
    foam: [178, 232, 247]
  }

  function randomSource(seed) {
    return () => (seed = seed * 16807 % 2147483647) / 2147483647
  }

  function drawStars([{ target, contentRect: { width, height } }]) {
    if (!width || !height) return

    const scale = Math.min(devicePixelRatio, 2, 2560 / Math.max(width, height))
    const w = target.width = Math.round(width * scale)
    const h = target.height = Math.round(height * scale)
    const ctx = target.getContext('2d')

    if (!ctx || !w || !h) return

    const step = Math.max(1, Math.max(w, h) / 820)
    const nx = Math.ceil(w / step)
    const ny = Math.ceil(h / step)
    const sky = ctx.createImageData(nx, ny)
    const stars = randomSource(719)

    for (let j = 0; j < ny; j++) {
      const y = j / ny

      for (let i = 0; i < nx; i++) {
        const x = i / nx
        const a = x * 1.7
        const dust = waves(a * 6 + 41, y * 6, 6)
        const d = y + x * 0.94 - 0.99 + dust * 0.072
        const lane = Math.exp(-d * d * 72)
        const haze = Math.exp(-d * d * 5)
        const glow = Math.exp(-3.6 * x * x - 3.3 * (1 - y) ** 2)
        const gas = waves(a * 19, y * 19 + 17, 5)
        const cloud = (0.49 + gas * 0.56 + dust * 0.34) * haze
        const gap = Math.exp(-1200 * (d + gas * 0.044) ** 2)
        const band = lane * clamp(0.52 + gas - dust * 0.46 - gap * 0.43)
        const light = (cloud * 20 + band * 45) * (1 - x * 0.64)
        const p = (j * nx + i) * 4

        sky.data[p] = 2 + glow * 67 + light
        sky.data[p + 1] = 8 + glow * 74 + light * 1.22 + haze * 12
        sky.data[p + 2] = 17 + glow * 77 + light * 1.39 + haze * 23
        sky.data[p + 3] = 255
      }
    }

    ctx.putImageData(sky, 0, 0)
    ctx.drawImage(target, 0, 0, nx, ny, 0, 0, w, h)

    const unit = Math.sqrt(w * h / 2073600)

    for (let i = 0; i < 31000; i++) {
      const x = stars()
      const y = i < 19000
        ? stars()
        : 0.99 - 0.94 * x + (stars() + stars() - 1) * 0.24

      if (y < 0 || y > 1) continue

      const bright = stars() ** 18
      const size = (0.7 + 1.75 * bright) * unit
      const tint = stars()

      ctx.fillStyle = tint < 0.09
        ? '#ffe1c2'
        : tint < 0.63
        ? '#bfdeff'
        : '#f5f8ff'

      ctx.globalAlpha = 0.13 + 0.42 * bright
      ctx.fillRect(x * w, y * h, size, size)

      if (bright > 0.95) {
        ctx.globalAlpha = 0.08
        ctx.beginPath()
        ctx.arc(
          x * w + size / 2,
          y * h + size / 2,
          size * 1.6,
          0,
          Math.PI * 2
        )
        ctx.fill()
      }
    }

    ctx.globalAlpha = 1
  }

  const random = randomSource(settings.seed)
  const grid = new Float32Array(65536)

  for (let i = 0; i < grid.length; i++) {
    grid[i] = random() * 2 - 1
  }

  const mix = (a, b, t) => a + (b - a) * t
  const clamp = x => Math.max(0, Math.min(1, x))

  function noise(x, y) {
    const i = Math.floor(x)
    const j = Math.floor(y)
    const a = (i & 255) + ((j & 255) << 8)
    const b = ((i + 1) & 255) + ((j & 255) << 8)

    x -= i
    y -= j
    x *= x * (3 - 2 * x)
    y *= y * (3 - 2 * y)

    return mix(
      mix(grid[a], grid[b], x),
      mix(grid[(a + 256) & 65535], grid[(b + 256) & 65535], x),
      y
    )
  }

  function waves(x, y, layers) {
    let sum = 0
    let weight = 0.6

    for (let i = 0; i < layers; i++) {
      sum += noise(x, y) * weight
      const nextX = 1.64 * x - 1.23 * y + 21
      y = 1.23 * x + 1.64 * y + 17
      x = nextX
      weight *= 0.52
    }

    return sum
  }

  function makeSurface(size) {
    const frame = context.createImageData(size, size)
    const pixels = frame.data
    const width = size * 2
    const tau = 2 * Math.PI
    const sin = new Float64Array(width)
    const cos = new Float64Array(width)

    for (let col = 0; col < width; col++) {
      const angle = (col / width - 0.5) * tau
      sin[col] = Math.sin(angle)
      cos[col] = Math.cos(angle)
    }

    const ocean = new Float32Array(width * size)
    const foam = new Float32Array(width * size)
    const chop = new Float32Array(width * size)
    const stride = 6
    const LONGITUDE = 0
    const SUN = 1
    const RIM = 2
    const GLINT = 3
    const REFLECTION = 4
    const DRIFT = 5
    const light = new Float32Array(size * size * stride)
    const starts = new Int32Array(size)
    const tilt = new Float32Array(size)
    const grain = randomSource(settings.seed + 56)
    const { ocean: dark, current: blue, foam: white } = settings

    function buildRow(row) {
      const y = 1 - (row + 0.5) * 2 / size
      const edge = Math.sqrt((1 + 4 / size) ** 2 - y * y)

      starts[row] = Math.max(0, Math.floor((1 - edge) * size / 2))
      tilt[row] = 0.5 + 0.5 * Math.sin(y * 15 + 3 * noise(3 * y, 1))

      for (let col = starts[row]; col < size - starts[row]; col++) {
        const x = (col + 0.5) * 2 / size - 1
        const z = Math.sqrt(Math.max(0, 1 - x * x - y * y))
        const incidence = x * lx + y * ly + z * lz
        const day = clamp(
          (incidence + Math.sqrt(incidence * incidence + 0.012)) / 2
        )
        const half = clamp((incidence + z) / Math.sqrt(2 + 2 * lz))
        const p = row * size + col

        pixels[p * 4 + 3] = 255

        const offset = p * stride

        light[offset + LONGITUDE] =
          (0.5 + Math.atan2(x, z) / tau) * width

        light[offset + SUN] =
          0.105 + 0.105 * z +
          (1.025 - 0.105 * z) * Math.pow(day, 0.86)

        light[offset + RIM] =
          Math.pow(clamp(incidence), 0.65) *
          (1.16 * Math.exp(-z * 16) + 0.36 * Math.exp(-z * 4.1))

        light[offset + GLINT] =
          incidence > 0 ? Math.pow(half, 560) : 0

        light[offset + REFLECTION] =
          incidence > 0 ? 0.29 * Math.pow(half, 72) : 0

        light[offset + DRIFT] = noise(x * 6, y * 8) * 2
      }

      buildWater(row, y)
    }

    function buildWater(row, y) {
      const radius = Math.sqrt(1 - y * y)

      for (let col = 0; col < width; col++) {
        const x = radius * sin[col]
        const z = radius * cos[col]
        const k = 1.6 / (0.6 + Math.max(0.12, z))
        const blend = clamp((0.22 - z) / 0.44)
        const weight = blend * blend * (3 - 2 * blend)
        const back = 1.6 / (0.6 + Math.max(0.12, -z))
        const i = row * width + col

        if (weight < 1) {
          paint(i, x * k, y * k, 1)
        }

        if (weight > 0) {
          paint(
            i,
            (-x * 0.87 + y * 0.49) * back + 0.25,
            (x * 0.49 + y * 0.87) * back - 0.12,
            weight
          )
        }
      }
    }

    function paint(i, u, v, weight) {
      const swell = waves(8 * u, 30 * v, 4)

      chop[i] = mix(
        chop[i],
        waves(u * 66 + swell * 2, v * 310 + swell * 6, 3) * 0.78 +
        0.3 * (grain() - 0.5),
        weight
      )

      ocean[i] = mix(
        ocean[i],
        clamp(0.34 + 0.68 * waves(u * 2, v * 2, 5) + 0.15 * swell),
        weight
      )

      let a = u * 0.84 + v * 0.54
      let b = v * 0.84 - u * 0.54

      for (let f = 2; f <= 64; f *= 2) {
        const strength = settings.turbulence / f
        const shift = noise(a * f + 12, b * f) * strength
        b += noise(a * f, b * f + 37) * strength
        a += shift
      }

      const spin = 3.8 * Math.exp(
        -14 * ((a - 0.26) ** 2 + (b - 0.06) ** 2)
      )

      const c = Math.cos(spin)
      const s = Math.sin(spin)
      const t = (a - 0.26) * c - (b - 0.06) * s + 0.26

      b = (a - 0.26) * s + (b - 0.06) * c + 0.06
      a = t

      const stream =
        b - 0.39 * a + 0.085 * Math.sin(9 * a) + 0.04 * swell

      const ribbon =
        Math.exp(-stream * stream * 50) *
        (0.64 + 0.23 * Math.sin(
          stream * 108 + waves(a * 6, b * 8, 4) * 6
        ))

      const mist = waves(a * 4 + 2, b * 10, 7)
      const spray = waves(a * 23, b * 82 + mist * 3, 5)

      foam[i] = mix(
        foam[i],
        clamp((mist + spray * 0.35 - 0.17) * 1.36 + ribbon * 0.84),
        weight
      )
    }

    function sample(field, base, pos) {
      if (pos < 0) pos += width
      if (pos >= width) pos -= width

      const left = pos | 0
      const right = left + 1 === width ? 0 : left + 1

      return mix(field[base + left], field[base + right], pos - left)
    }

    function render(seconds, visibleFraction) {
      const columns = Math.min(
        size,
        Math.ceil(size * visibleFraction) + 2
      )

      const fraction =
        (seconds % settings.rotationSeconds) / settings.rotationSeconds

      const turn = fraction * width
      const time = fraction * tau
      const cycles = settings.waterCycles
      const phase = Math.sin(time * cycles)
      const cross = Math.cos(time * cycles)
      const flowTime = time * Math.round(cycles * 0.48)
      const rippleTime = time * Math.round(cycles * 1.16)
      const tideTime = time * Math.round(cycles * 0.4)

      for (let row = 0; row < size; row++) {
        const base = row * width

        const flow =
          width * 0.0025 *
          Math.sin(flowTime + row * 12 / size) * tilt[row]

        const ripple =
          width * 0.0018 *
          Math.sin(rippleTime + row * 37 / size)

        const tide =
          width * 0.0014 *
          Math.sin(tideTime + row * 5 / size)

        const end = Math.min(columns, size - starts[row])

        for (let col = starts[row]; col < end; col++) {
          const p = row * size + col
          const offset = p * stride
          const lon = light[offset + LONGITUDE] - turn
          const local = light[offset + DRIFT]
          const water = lon + flow + local * tide

          const wave =
            sample(chop, base, water + ripple + phase * local) * 0.82 +
            sample(chop, base, water - ripple + cross * local + 13) * 0.52

          const colour = clamp(
            sample(ocean, base, water) + 0.16 * wave
          )

          const cloud = clamp(
            sample(foam, base, lon + 2 * flow - tide * local) +
            0.08 * wave
          )

          let shine = light[offset + REFLECTION]

          if (light[offset + GLINT]) {
            const glint = clamp(0.55 + wave * 1.6)

            shine += light[offset + GLINT] *
              (0.27 + glint * glint * glint * glint * 1.14)
          }

          const sun = light[offset + SUN]
          const rim = light[offset + RIM]

          const shadow = sample(
            foam,
            base,
            lon + 2 * flow - tide * local - width * 0.0016
          )

          const sea =
            (1 - cloud) * sun *
            (1 - 0.32 * Math.max(0, shadow - cloud))

          const scatter = 0.09 * sea + rim
          const spec = 255 * shine * sea
          const lit = sea * (1 + 0.16 * wave)
          const crest = cloud * sun

          pixels[p * 4] =
            1 + mix(dark[0], blue[0], colour) * lit +
            83 * scatter + 1.12 * spec + white[0] * crest

          pixels[p * 4 + 1] =
            4 + mix(dark[1], blue[1], colour) * lit +
            189 * scatter + spec + white[1] * crest

          pixels[p * 4 + 2] =
            10 + mix(dark[2], blue[2], colour) * lit +
            240 * scatter + spec + white[2] * crest
        }
      }

      context.putImageData(frame, 0, 0, 0, 0, columns, size)
    }

    let row = 0

    function buildBatch() {
      const deadline = performance.now() + settings.buildBudgetMs

      do {
        buildRow(row++)
      } while (row < size && performance.now() < deadline)

      return row === size
    }

    return { size, buildBatch, render }
  }

  const reduced = matchMedia('(prefers-reduced-motion: reduce)')

  let visible = false
  let visibleFraction = 1
  let surface
  let pending
  let targetSize
  let last = 0
  let elapsed = 0
  let request

  function measure() {
    const bounds = globe.getBoundingClientRect()

    if (!bounds.width) return

    visibleFraction = clamp(
      (document.documentElement.clientWidth - bounds.left) / bounds.width
    )

    const pixels = Math.round(
      globe.clientWidth * Math.min(devicePixelRatio, 2) * 1.15
    )

    targetSize = Math.min(settings.resolution, Math.max(384, pixels))
  }

  function tick(now) {
    const ready = pending?.buildBatch()

    if (ready) {
      surface = pending
      pending = null

      if (globe.width !== surface.size) {
        globe.width = globe.height = surface.size
      }
    }

    const delta = now - last

    if (
      surface &&
      (ready ||
        (!reduced.matches &&
          delta >= 1000 / settings.framesPerSecond - 1))
    ) {
      if (!reduced.matches) elapsed += delta / 1000

      last = now
      surface.render(elapsed, visibleFraction)
    }

    if (ready && surface.size < targetSize) {
      pending = makeSurface(targetSize)
    }

    if (pending || !reduced.matches) {
      request = requestAnimationFrame(tick)
    }
  }

  function resume() {
    cancelAnimationFrame(request)

    if (!visible || document.hidden) return

    measure()

    if (!surface && !pending) {
      pending = makeSurface(globe.width)
    }

    if (surface && reduced.matches) {
      surface.render(elapsed, visibleFraction)
    }

    last = performance.now()

    if (pending || !reduced.matches) {
      request = requestAnimationFrame(tick)
    }
  }

  new ResizeObserver(drawStars).observe(
    document.getElementById('stars')
  )

  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting
    resume()
  }).observe(globe)

  const layout = new ResizeObserver(() => {
    if (!visible || document.hidden) return

    measure()

    if (surface && reduced.matches) {
      surface.render(elapsed, visibleFraction)
    }
  })

  layout.observe(globe)
  layout.observe(document.querySelector('.hero'))

  document.addEventListener('visibilitychange', resume)
  reduced.addEventListener('change', resume)
}
