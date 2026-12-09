# Using the CICERO pages on a remote computer (SSH only)

CICERO usually runs on the analysis computer, which you reach only through `ssh` and which has no browser for you.
The pages are still the way to look at the results and to write comments. They are served by a small web server on
the analysis computer, and your laptop's browser reaches that server through the SSH connection (an "SSH tunnel").
Nothing is copied to the laptop. Comments you type are saved straight into the campaign on the analysis computer
(`DIR/reviews.js`).

## The short version

On the analysis computer (in your usual ssh session):

```
run_CICERO --campaign DIR --serve
```

It prints two lines for your laptop, for example:

```
ssh -N -L 8765:localhost:8765 you@analysis.example.edu      # in a new laptop terminal; leave it open
http://localhost:8765/index.html                             # in the laptop's browser
```

That's all. Close the laptop terminal when you are done; the server stops by itself after 12 hours without a visit.

## What `--serve` does

- It starts the page server in the background on the analysis computer (port 8765, or the next free port if
  someone else uses 8765 there; the printed lines then show the right port).
- It does not open a browser on the analysis computer and does not process any data.
- The server keeps running after you log out. Running `--serve` again on the same campaign reuses it.
- Every run of `run_CICERO ... --campaign DIR` also starts this server, so after a run you can skip `--serve` and
  use the port the run printed.
- Stop it at once: `pkill -f "review_server.py DIR"` (DIR as the full path that `--serve` printed).

The server listens only on the analysis computer itself (127.0.0.1). Other people on the network cannot reach it;
only someone who can ssh into that computer as a user can use the tunnel.

## The ssh line, explained

```
ssh -N -L 8765:localhost:8765 you@analysis.example.edu
```

- `-L 8765:localhost:8765`: the laptop's port 8765 leads to port 8765 on the analysis computer.
- `-N`: no shell, only the tunnel (the terminal looks idle; that's expected).
- Through a gateway (jump host): add `-J you@gateway.example.edu`.
- Port 8765 already used on the laptop (e.g. two campaigns at once): pick another laptop port,
  `-L 9000:localhost:8765`, and open `http://localhost:9000/index.html`.

To make it permanent, add to the laptop's `~/.ssh/config`:

```
Host cicero
    HostName analysis.example.edu
    User you
    LocalForward 8765 localhost:8765
    # ProxyJump you@gateway.example.edu     (if needed)
```

Then `ssh cicero` gives your usual shell *and* the tunnel; open `http://localhost:8765/index.html`.

## VS Code (Remote-SSH)

If you work on the analysis computer through VS Code's Remote-SSH, you do not need the ssh line:

1. `run_CICERO --campaign DIR --serve` in the VS Code terminal.
2. VS Code usually offers "Open in Browser" for the port by itself. If not: **Ports** panel → **Forward a Port** →
   8765 (or the port `--serve` printed) → the globe icon opens it in your browser.

## Without any browser

- `run_CICERO --campaign DIR --export-summary [--phase N]` writes each module's phase summary as text and PDF into
  `DIR/summaries/phase<N>/` (with every comment so far). Read them in VS Code or copy them to the laptop
  (`scp you@analysis.example.edu:DIR/summaries/phase1/*.pdf .`). Comments cannot be written this way.
- Or copy the whole campaign to the laptop (`rsync -a you@analysis.example.edu:DIR/ ./DIR/`) and open
  `DIR/index.html` by double-click. Comments then go into the laptop copy's `reviews.js`. Bring them back with
  `python commissioning/reviews.py DIR --import laptop_copy/reviews.js` on the analysis computer.

## Troubleshooting

| What you see | What to do |
|---|---|
| The browser says the connection was refused | The tunnel is not open (start the ssh line again), or the server stopped (run `--serve` again). |
| `bind: Address already in use` from ssh | Port 8765 is used on the laptop: use `-L 9000:localhost:8765` and `localhost:9000`. |
| The page opens but comments do not save | Check `DIR/logs/review_helper.log` on the analysis computer; run `--serve` again. |
| `--serve` printed another port (e.g. 8766) | Someone else's server uses 8765 there: use the printed port in both places of the ssh line. |
