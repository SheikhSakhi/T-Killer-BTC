# Turn on email: signals and results reach the owner

Why: the Oracle VM cannot reach Gmail's mail servers (ports 465 and 587 are cut), so no email has ever left the
server. Email now goes over HTTPS through Brevo (free, 300 emails a day; the system sends ~25-30).

## 1. Owner: Brevo account (5 minutes)
1. Sign up at brevo.com (free plan).
2. Senders, Domains & Dedicated IPs → Senders → Add a sender: the same Gmail address the bot sends from.
   Confirm it with the link Brevo emails to that address.
3. SMTP & API → API Keys → Generate a new API key. Copy it. Do not send it in chat; give it to the tech person
   privately, or type it yourself on the server.

## 2. Tech person: one command on the server (3 minutes)
Connect (ssh -i <key file> ubuntu@92.5.0.210), then:

    bash /opt/tkiller/deploy/add_sentinel.sh

It asks for the Brevo API key (typing is invisible: paste once, press Enter), sends a test email, installs
scikit-learn, trains the 10-minute sentinel once and starts its timers.

Success: it prints `True` after "== test email", the test email "T-Killer test" arrives (check Spam), and the
last table lists `tk-sentinel.timer` and `tk-sentinel-train.timer`.

If it prints `brevo 401`: the key was pasted wrong, run the script again.
If it prints `brevo 400 ... sender`: the sender address is not confirmed in Brevo (step 1.2).

## 3. What the owner then receives
| Email | When |
|---|---|
| Hourly model: forecast for the next hour, what moved the price, what it learned, score | every hour at :01 UTC |
| 10-minute sentinel signal | only when a confidence level is proven out of sample and live (now: silent) |
| XAUUSDT daily decision (entry, stop, target, size) | 00:05 UTC |

Everything is also in the repo: data/hourly/latest.md, data/sentinel/latest.md, data/xau/signals.csv.
In Claude, ask "что по модели" / "что по наблюдателю" / "что по золоту".
