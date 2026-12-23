# Deploying the 2027 revamp (needs the owner's approval; nothing here has been run)

## What is live now (read on 2026-12-21)
- `/Users/massnomis/supermarket2`, branch `basket-town-pick`, commit `7784032`.
- `uvicorn app.main:app --port 8800`, started from `supermarket2/api`. No LaunchAgent for it was found.
- The running process is older than its checkout: it has no `/api/places` or `/api/geo/hoods`.
- It serves `web/dist` straight from disk, so **building in that checkout changes the live site at once**.

## Deploy
1. Back up the built site and note the commit:
   `cp -R ~/supermarket2/web/dist ~/supermarket2/web/dist.pre-revamp; git -C ~/supermarket2 rev-parse HEAD`
2. Record how the running API is configured (its environment variables) so it can be started the same way.
3. In `~/supermarket2`, with a clean tree:
   `git fetch ~/leahmass/supermarket2-revamp revamp/ui-2027 && git switch -c revamp/ui-2027 FETCH_HEAD`
   (this includes `70349db`, one commit ahead of what is live).
4. Restart the API first, with the same environment, plus optionally
   `SUPERMARKETS2_CACHE_DIR="$HOME/Library/Application Support/supermarket2"` and `SUPERMARKETS2_WARM=1`.
5. `cd web && npm run build`.
6. Check: `/api/health`, `/api/places`, `/basket` (compare a list), `/deals` (load more), `/meat`.

## Roll back
1. `git -C ~/supermarket2 switch basket-town-pick` (at `7784032`).
2. `rm -rf ~/supermarket2/web/dist && mv ~/supermarket2/web/dist.pre-revamp ~/supermarket2/web/dist`
3. Restart the API the same way as before, without the two new variables.

The revamp changes no data or cache formats. Its only new files on disk are in `SUPERMARKETS2_CACHE_DIR`, which can be deleted.

Inside the new checkout, the tag `pre-revamp` marks the starting point (`git diff pre-revamp`).
