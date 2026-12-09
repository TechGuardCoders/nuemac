# Handoff: publish nuemac.dev on Hostinger

You are uploading the Nuemac website to Hostinger. The site is static. There is no build, no database, and no server process. When you finish, `https://nuemac.dev/` serves the Return of the Mac page.

Do this yourself if you have hPanel, FTP, or SFTP. If you do not, stop and ask the person for access. Do not invent a hostname, username, password, or API token. Do not write a password into the repo, a commit, or a chat log.

## Source

Clone this branch, not `main`:

```bash
git clone --branch cursor/nuemac-return-of-the-mac-site-263d --depth 1 \
  https://github.com/TechGuardCoders/nuemac.git
cd nuemac
```

`main` still has the older GitHub Pages page until pull request 6 merges. Deploying `main` would publish the wrong site. Before you upload, confirm the tree is the new page:

```bash
test -f docs/app.js
grep -q "Pick the Mac." docs/index.html
grep -q "64 GB · Qwen4" docs/index.html
```

All three must succeed. The pull request is https://github.com/TechGuardCoders/nuemac/pull/6.

## What gets uploaded

Upload the **contents** of `docs/` into the document root of `nuemac.dev`. `index.html` must sit in that root. If the public URL becomes `https://nuemac.dev/docs/`, the folder was nested one level too deep. Move the files up.

Keep these paths relative to the document root:

```
index.html
styles.css
app.js
hero-canvas.js
scene.js
supported-models.md
assets/tg-monogram.png
assets/techguard-wordmark.png
assets/infographic.png
assets/infographic.html
assets/infographic-turbo.png
assets/infographic-turbo.html
recipes/README.md
recipes/adding-a-family.md
recipes/inkling-2-mini.md
recipes/qwen4-35b-a3b.md
recipes/qwen4-dflash2-notes.md
```

The whole `docs/` tree is about 1.1 MB. The largest file is `assets/infographic-turbo.png` (about 570 KB). The homepage loads `styles.css`, `app.js`, `hero-canvas.js`, `scene.js`, `assets/tg-monogram.png`, and `assets/techguard-wordmark.png`. The device card links to `recipes/qwen4-35b-a3b.md`, so that recipe has to be on the host too.

Do not upload the rest of the repository. Leave `engine/`, `install.sh`, `models/`, `results/`, `README.md`, and this file off the web host. Homepage links to benchmark reports are already absolute GitHub URLs. Recipe pages link back to `../results/` in the repo; those reports stay on GitHub and will 404 on the domain. That is expected.

Do not add a `CNAME` file. Do not publish this through any other app host. Do not change canonical or Open Graph tags during the upload. Canonical is already `https://nuemac.dev/`. The social image stays on `https://techguardcoders.github.io/nuemac/assets/infographic-turbo.png` until the domain is serving the new PNG. After `https://nuemac.dev/assets/infographic-turbo.png` returns 200, that image URL in `index.html` can move to the domain. It is not required for the site to work.

## Where it goes

The document root is whichever directory Hostinger uses for `nuemac.dev`. Read it from hPanel. It is often `public_html` for the account’s primary domain, and `domains/nuemac.dev/public_html` when the domain is an addon. Use the folder the panel shows for this domain.

If that folder already holds a different site, stop. Do not overwrite it. Ask which directory is dedicated to `nuemac.dev`.

A default Hostinger placeholder `index.html` in an otherwise empty root should be replaced by this one.

## Upload

Zip the contents, not the `docs` directory itself:

```bash
cd docs
zip -r ../nuemac-dev-site.zip . -x '*.DS_Store'
```

The zip’s top level must be `index.html`, not `docs/index.html`. Check with `unzip -l ../nuemac-dev-site.zip | head`.

Then use one of these:

1. **File Manager.** hPanel → Websites → the site for `nuemac.dev` → File Manager. Open the document root. Upload `nuemac-dev-site.zip`. Extract it there. Delete the zip afterward. Delete a leftover Hostinger `default.php` or placeholder `index.html` only when this `index.html` is the one that contains `Pick the Mac.`
2. **SFTP.** In hPanel open Files → FTP Accounts, or the SSH details if the plan has SSH. Use the host, port, username, and document-root path printed there. Upload the contents of local `docs/` to that remote root. Port 22 is SFTP when SSH is enabled. Plain FTP is whatever port the panel lists, often 21.

Do not guess `ftp.nuemac.dev` or a username. Copy them from the panel. If a login fails, stop and ask. Do not create a new FTP account unless the person asks you to.

## DNS and HTTPS

The domain is `nuemac.dev`. Apex and `www` should both reach this hosting.

- If the domain is registered at Hostinger, leave the nameservers on the ones hPanel shows for this plan. Do not type nameservers from memory.
- If DNS is elsewhere, set the A record for `@` and `www` to the server IP shown on the website’s hPanel page. Remove a conflicting A or AAAA record that still points somewhere else.

Wait until `dig +short nuemac.dev` returns that IP, then install the free SSL certificate in hPanel (SSL → the domain → install). Turn on force HTTPS so `http://nuemac.dev/` redirects to `https://nuemac.dev/`. SSL will fail while DNS still points away from Hostinger. Fix DNS first. Do not click through a certificate error and call it done.

`www.nuemac.dev` should redirect to `https://nuemac.dev/` or serve the same files. Set that in the panel’s domain settings if the www host is a separate folder.

## Prove it

From a machine that is not the server:

```bash
curl -fsSIL https://nuemac.dev/ | head -n 20
curl -fsS https://nuemac.dev/ | grep -o "Pick the Mac."
for path in styles.css app.js hero-canvas.js scene.js \
  assets/tg-monogram.png assets/techguard-wordmark.png \
  assets/infographic-turbo.png recipes/qwen4-35b-a3b.md supported-models.md
do
  code=$(curl -s -o /dev/null -w "%{http_code}" "https://nuemac.dev/$path")
  echo "$code  /$path"
done
curl -s -o /dev/null -w "%{http_code}\n" https://nuemac.dev/docs/
```

Expected:

- `https://nuemac.dev/` is HTTPS, status 200, and the body contains `Pick the Mac.`
- Every path in the loop is 200.
- `https://nuemac.dev/docs/` is 404. A 200 there means the files were nested inside `docs/`.

Then open the site in a browser and do these four things:

1. The hero headline is the chamfered face, and the tier ribbon reads 16 GB Inkling, 24 GB Inkling 256K, and 64 GB Qwen4.
2. Open Your Mac. Choose MacBook Air 13-inch (M4, 2025) · 16 GB. The package is `inkling-2-mini-tg`.
3. Choose Mac Studio (M4 Max, 2025) · 64 GB. The command is the manual Turbo recipe (`sudo sysctl iogpu.wired_limit_mb=60000` and `server.py`). It must not be `install.sh` with `--model qwen4-35b-a3b-oq4e`.
4. Choose Mac mini (M4 Pro, 2024) · 64 GB. That is also Qwen4. Choose the same Studio at 36 GB. That is `inkling-2-mini-oq3e`.

GitHub Pages at https://techguardcoders.github.io/nuemac/ does not change because of this upload. It updates only when pull request 6 merges into `main`. Leave that URL up as the mirror.

## Report back

Tell the person:

- The document root you wrote to.
- The commit you deployed (`git rev-parse --short HEAD`).
- That `https://nuemac.dev/` returns the new page over HTTPS.
- Anything you could not do, such as DNS still propagating or SSL still pending, and the exact panel message.
