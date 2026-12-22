setupModelPage()

function setupModelPage() {
  const hero = document.querySelector('main')
  const banner = document.querySelector('.model-banner')
  buildBanner(banner)
  const observer = new IntersectionObserver(entries => {
    for (const entry of entries) {
      entry.target.classList.toggle('offscreen', !entry.isIntersecting)
    }
  }, { rootMargin: '120px 0px' })
  observer.observe(hero)
  observer.observe(banner)
}

function buildBanner(banner) {
  const models = JSON.parse(banner.dataset.models)
  const row = document.createElement('ul')
  for (const [slug, name] of models) {
    const item = document.createElement('li')
    const icon = document.createElement('img')
    icon.src = '../models/icons/' + slug + '.svg'
    icon.alt = ''
    item.append(icon, name)
    row.append(item)
  }

  const repeat = row.cloneNode(true)
  repeat.setAttribute('aria-hidden', 'true')
  banner.append(row, repeat)
}
