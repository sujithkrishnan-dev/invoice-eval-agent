from invoice_eval.generate import generate_dataset
from invoice_eval.generator import Invoice, generate_invoice


def test_generate_writes_png_and_reloadable_json(tmp_path):
    generate_dataset(3, tmp_path)
    for i in range(1, 4):
        png = tmp_path / f"inv_{i:04d}.png"
        js = tmp_path / f"inv_{i:04d}.json"
        assert png.exists() and png.stat().st_size > 0
        assert Invoice.model_validate_json(js.read_text()) == generate_invoice(i)
