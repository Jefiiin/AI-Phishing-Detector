# AI Phishing Detector

Checks a link **without opening it** and explains its verdict: which parts of the URL look suspicious, which brand it imitates, and how risky it is.

| Genuine login page | Fake PayPal link |
|---|---|
| ![safe](docs/dashboard_safe.png) | ![phish](docs/dashboard_phish.png) |

## How it works
1. **Character n-gram model.** The URL is read as 3 to 5 letter patterns and scored by logistic regression (trained on about 770,000 links, 3 public datasets).
2. **Popular-site list.** Domains in the Moz Top 500 are trusted (sites that let anyone publish pages, such as Google Drive or blogspot, are excluded).
3. **Rules.** Brand name on the wrong domain (`paypal.com.verify.example.net`), IP-number hosts, `@` tricks and punycode.
4. **Explanation.** Each character is shaded by how much it pushed the score, so the verdict is not a black box.

## Results (held-out test: 146,408 URLs from websites never seen in training)
| | False alarms on safe links | Phishing caught | Precision |
|---|---|---|---|
| Model alone (Medium+) | 7.9% | 86.6% | 83.6% |
| **Model + list + rules (Medium+)** | **3.5%** | **86.3%** | **91.9%** |
| **Model + list + rules (High only)** | **0.8%** | **73.3%** | **97.8%** |

ROC-AUC of the model alone: 0.959. The test set is 32% phishing, which is far more than real inboxes, so real-world precision would be lower.

### Lessons from version 1
The first version (Random Forest on 53 URL features, one dataset) scored 84% accuracy, **but fell apart on other data**: ROC-AUC 0.68 when trained on that dataset and tested on a second one, and 0.74 the other way round. Each public dataset has its own shortcut (one has legit links with no path, another has only `https://www.` sites), so models learn the dataset instead of phishing. Version 2 pools three datasets so no single shortcut works, splits train and test by website (no domain is in both), and is judged on slices (links with a path vs bare domains).

I also wrote a small informal stress test of 42 real modern links and 15 made-up phishing links: 3 of 42 safe links flagged and 14 of 15 phishing links caught. It is a sanity check, not a benchmark.

## Run it
```
pip install -r requirements.txt
python train.py            # downloads the datasets (about 150 MB) and retrains in about a minute
streamlit run app.py
python -m pytest -q        # 6 tests
```

## Limitations
- Only the URL text is examined, not the page, certificate or domain age.
- The safe links in the public datasets are not a perfect picture of real traffic.
- The popular-site list waves through the roughly 0.5% of test phishing that sits on those domains, and a typo-squat such as `steamcommunlty` can slip past the brand rule.
- A student project, not a security product.

## Data and credits
- Malicious and legitimate URLs: [faizann24/Using-machine-learning-to-detect-malicious-URLs](https://github.com/faizann24/Using-machine-learning-to-detect-malicious-URLs)
- Fresh phishing feed: [mitchellkrogza/Phishing.Database](https://github.com/mitchellkrogza/Phishing.Database)
- PhiUSIIL dataset (CC BY 4.0): Prasad & Chandra, *Computers & Security*, 2024, via a GitHub mirror
- Popular sites: Moz Top 500 through the MIT-licensed [top-sites](https://github.com/Kikobeats/top-sites) package
- Version 1 dataset: Vrbančič et al., *Data in Brief*, 2020

Code under the MIT License.
