# XOR Problemi – Yapay Sinir Ağları ile Çözüm (NumPy)

Bu mini deney, **tek katmanlı doğrusal bir modelin XOR’u öğrenemediğini**, buna karşın **en az bir gizli katman içeren çok katmanlı bir ağın (MLP)** XOR’u öğrenebildiğini gösterir.

## Kurulum

Python 3.10+ önerilir.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Çalıştırma

Windows terminalinde Türkçe karakterler bozuk görünürse, önce UTF-8 kod sayfasına geçin:

```bash
chcp 65001
```

```bash
python xor_mlp_numpy.py
```

İsterseniz hiperparametreleri değiştirebilirsiniz:

```bash
python xor_mlp_numpy.py --hidden 4 --lr 0.5 --epochs 30000 --print-every 3000
```

## Beklenen Çıktı

- Önce **lojistik regresyon** (tek katman) için tahminler basılacak; genellikle XOR etiketlerini aynı anda doğru yapamaz.
- Sonra **MLP** eğitilecek; eğitim ilerledikçe `loss` düşer ve `preds` çıktısı **[0, 1, 1, 0]**’a yaklaşır.

