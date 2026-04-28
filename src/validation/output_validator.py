import re
from datetime import datetime
from typing import Dict

_DATE_FORMATS = [
    "%m/%d/%Y", "%d/%m/%Y",
    "%Y-%m-%d", "%Y/%m/%d",
    "%B %d, %Y", "%b %d, %Y",
    "%B %d %Y",  "%b %d %Y",
]
_STRIP_CURRENCY = re.compile(r'[\$€£\s]')
_EU_AMOUNT = re.compile(r'^\d{1,3}(\.\d{3})?,\d{2}$')


class OutputValidator:
    """Normalize raw extracted fields to consistent formats."""

    def normalize(self, record: Dict) -> Dict:
        return {
            "vendor": self._clean_vendor(record.get("vendor", "")),
            "date": self._normalize_date(record.get("date", "")),
            "total_price": self._normalize_amount(record.get("total_price", "")),
        }

    def _normalize_date(self, date_str: str) -> str:
        """Parse any supported date format → ISO 8601 (YYYY-MM-DD)."""
        cleaned = re.sub(r'[.\-]', '/', date_str.strip())
        for fmt in _DATE_FORMATS:
            try:
                return datetime.strptime(cleaned, fmt).strftime("%Y-%m-%d")
            except ValueError:
                continue
        return date_str

    def _normalize_amount(self, amount_str: str) -> str:
        """Normalise US (1,234.56) and EU (1.234,56) formats → '1234.56'."""
        cleaned = _STRIP_CURRENCY.sub('', amount_str.strip())
        if _EU_AMOUNT.match(cleaned):
            # EU format: dots are thousand separators, comma is decimal
            cleaned = cleaned.replace('.', '').replace(',', '.')
        else:
            cleaned = cleaned.replace(',', '')
        try:
            return f"{float(cleaned):.2f}"
        except ValueError:
            return amount_str

    def _clean_vendor(self, vendor: str) -> str:
        vendor = vendor.strip().rstrip('.,;:')
        return ' '.join(word.capitalize() for word in vendor.split())
