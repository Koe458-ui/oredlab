setupMenu()
setupDialogs()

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
