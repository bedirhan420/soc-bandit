"""Doğruluk (sanity) testleri — ilgili haftada `skip` kaldırılır. Bunlar yazılmadan deney çalıştırılmaz."""
import pytest

pytestmark = pytest.mark.sanity

TODO = [
    ("Hafta 3", "UCB1 sabit Bernoulli ortamında alt-doğrusal (≈ log t) pişmanlık"),
    ("Hafta 3", "Thompson ve ε-greedy rastgeleden anlamlı iyi"),
    ("Hafta 4", "LinUCB doğrusal tıklama modelinde (E0) alt-doğrusal pişmanlık ve UCB1'den iyi"),
    ("Hafta 4", "neighbor_weight=0 iken net_linucb ≡ linucb (aynı seçimler)"),
    ("Hafta 4", "HubPlacement seçtiği düğümlerin dereceleri rastgele seçimden büyük"),
]


@pytest.mark.parametrize("week,description", TODO)
def test_todo(week, description):
    pytest.skip(f"{week}: {description}")
