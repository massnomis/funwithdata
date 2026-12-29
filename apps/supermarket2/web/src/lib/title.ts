// One name for the site, everywhere a visitor (or a checker) can read it:
// the static <title> and og:title in index.html, and the tab title the app
// sets once it loads. They used to disagree — the served page said
// "Basket Map – Israel grocery prices" and the loaded home page then
// renamed its tab "Overview · Basket Map" — so the live build could not
// be matched to the clone by its title. tests/title.test.ts pins all
// three to HOME_TITLE.
export const HOME_TITLE = 'Basket Map – Israel grocery prices'

export function pageTitle(pathname: string, label: string | undefined): string {
  if (pathname === '/' || !label) return HOME_TITLE
  return `${label} · Basket Map`
}
