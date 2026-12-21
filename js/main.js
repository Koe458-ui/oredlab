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
      sky.data[p+1] = 8 + glow * 74 + light * 1.22 + haze * 12
      sky.data[p+2] = 17 + glow * 77 + light * 1.39 + haze * 23
      sky.data[p+3] = 255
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
