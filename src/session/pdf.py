"""PDF z raportu sesji: przeglądarka oparta na Chromium (Edge albo Chrome) drukuje HTML w trybie bez okna."""
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

PDF_TIMEOUT_SECONDS = 120

_CANDIDATES = [
    r"%ProgramFiles(x86)%\Microsoft\Edge\Application\msedge.exe",
    r"%ProgramFiles%\Microsoft\Edge\Application\msedge.exe",
    r"%ProgramFiles%\Google\Chrome\Application\chrome.exe",
    r"%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe",
    r"%LocalAppData%\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
]
_ON_PATH = ["msedge", "chrome", "google-chrome", "chromium", "chromium-browser", "microsoft-edge"]


def find_browser() -> str | None:
    """Ścieżka do Edge/Chrome/Chromium (zmienna PDF_BROWSER ma pierwszeństwo) albo None."""
    override = os.getenv("PDF_BROWSER")
    if override and Path(override).is_file():
        return override
    for candidate in _CANDIDATES:
        path = Path(os.path.expandvars(candidate))
        if "%" not in str(path) and path.is_file():
            return str(path)
    for name in _ON_PATH:
        found = shutil.which(name)
        if found:
            return found
    return None


def html_to_pdf(html_path: Path, pdf_path: Path | None = None, browser: str | None = None) -> Path:
    """
    Drukuje raport HTML do PDF (A4, styl @media print z raportu). Zwraca ścieżkę PDF.
    Rzuca RuntimeError, gdy nie ma przeglądarki albo wydruk się nie udał.
    """
    html_path = Path(html_path).resolve()
    pdf_path = Path(pdf_path or html_path.with_suffix(".pdf")).resolve()
    browser = browser or find_browser()
    if browser is None:
        raise RuntimeError("Nie znaleziono Edge ani Chrome (ustaw PDF_BROWSER na ścieżkę do przeglądarki).")

    # Osobny, tymczasowy profil: wydruk nie koliduje z otwartą przeglądarką użytkownika.
    with tempfile.TemporaryDirectory(prefix="rpg_pdf_") as profile:
        cmd = [
            browser,
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            "--disable-extensions",
            f"--user-data-dir={profile}",
            "--no-pdf-header-footer",
            "--print-to-pdf-no-header",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ]
        if pdf_path.exists():
            pdf_path.unlink()
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=PDF_TIMEOUT_SECONDS, check=False)
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"Przeglądarka nie zapisała PDF w ciągu {PDF_TIMEOUT_SECONDS} s.") from exc
    if not pdf_path.is_file() or pdf_path.stat().st_size == 0:
        raise RuntimeError(f"Przeglądarka nie utworzyła pliku {pdf_path.name}.")
    return pdf_path
