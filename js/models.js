setupModels()

function setupModels() {
  const desktop = matchMedia('(hover: hover) and (pointer: fine) and (prefers-reduced-motion: no-preference)')
  let active
  let pending

  function pause() {
    active?.classList.remove('playing')
    active = null
    pending?.abort()
    pending = null
  }

  desktop.addEventListener('change', pause)
  document.addEventListener('visibilitychange', pause)
  window.addEventListener('pagehide', pause)

  for (const card of document.querySelectorAll('.model-box')) {
    const art = card.querySelector('.model-art')
    card.addEventListener('pointerleave', pause)
    card.addEventListener('pointercancel', pause)
    card.addEventListener('pointerenter', async event => {
      if (!desktop.matches || event.pointerType !== 'mouse') return
      pause()
      active = art
      art.classList.add('playing')
      if (art.shadowRoot) return
      const controller = new AbortController()
      pending = controller
      try {
        const { signal } = controller
        const response = await fetch(art.dataset.src, { signal })
        if (!response.ok) throw new Error(response.statusText)
        const text = await response.text()
        if (signal.aborted) return
        const svg = new DOMParser().parseFromString(text, 'image/svg+xml').documentElement
        if (svg.localName !== 'svg') return
        const root = art.attachShadow({ mode: 'open' })
        const slot = document.createElement('slot')
        const link = document.createElement('link')
        link.rel = 'stylesheet'
        link.href = 'css/model-animation.css'
        link.onload = () => slot.replaceWith(document.importNode(svg, true))
        root.append(slot, link)
      } catch (error) {
        if (!controller.signal.aborted) console.warn('Model preview unavailable', error)
      } finally {
        if (pending === controller) pending = null
      }
    })
  }
}
