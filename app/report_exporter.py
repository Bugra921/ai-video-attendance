"""
Raporlama Modülü (app/report_exporter.py)
Yoklama ve tespit verilerini profesyonelce biçimlendirilmiş Excel (.xlsx)
ve Windows uyumlu UTF-8-BOM CSV (.csv) formatlarında dışa aktarır.
"""

import os
import logging
from typing import Optional, List, Dict, Any
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

logger = logging.getLogger(__name__)


class ReportExporter:
    """Yoklama raporlarını biçimlendirilmiş Excel ve CSV olarak üreten sınıf."""

    def __init__(self, output_dir: str = "reports"):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)

    def _resolve_output_path(self, target_path: str, default_ext: str) -> str:
        """Dosya yolunu belirler ve eksik uzantıyı ekler."""
        if not target_path.endswith(default_ext):
            target_path += default_ext
        if not os.path.isabs(target_path) and os.path.dirname(target_path) == "":
            target_path = os.path.join(self.output_dir, target_path)
        os.makedirs(os.path.dirname(os.path.abspath(target_path)), exist_ok=True)
        return os.path.abspath(target_path)

    def export_attendance_to_excel(
        self,
        records: List[Dict[str, Any]],
        filename_or_path: str,
        summary_stats: Optional[Dict[str, Any]] = None,
        title: str = "AKILLI KAMERA YOKLAMA RAPORU"
    ) -> str:
        """
        Yoklama kayıtlarını renk kodlu ve profesyonel stilli Excel (.xlsx) dosyasına yazar.

        Args:
            records: Yoklama kayıtları listesi (s.full_name, a.date, a.review_status vb.)
            filename_or_path: Çıktı dosya adı veya tam yolu
            summary_stats: Opsiyonel özet istatistik sözlüğü
            title: Rapor ana başlığı

        Returns:
            Oluşturulan Excel dosyasının mutlak yolu
        """
        target_path = self._resolve_output_path(filename_or_path, ".xlsx")

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Yoklama Raporu"
        ws.views.sheetView[0].showGridLines = True

        # Tanımlı Renkler ve Stiller
        navy_dark = "1E293B"
        blue_header = "2563EB"
        gray_summary = "F1F5F9"
        border_color = "CBD5E1"

        thin_side = Side(border_style="thin", color=border_color)
        grid_border = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)

        status_styles = {
            "Geldi": {
                "fill": PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid"),
                "font": Font(name="Segoe UI", size=10, bold=True, color="166534")
            },
            "Geç Kaldı": {
                "fill": PatternFill(start_color="FEF3C7", end_color="FEF3C7", fill_type="solid"),
                "font": Font(name="Segoe UI", size=10, bold=True, color="92400E")
            },
            "Gelmeyen": {
                "fill": PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid"),
                "font": Font(name="Segoe UI", size=10, bold=True, color="991B1B")
            },
            "İzinli": {
                "fill": PatternFill(start_color="DBEAFE", end_color="DBEAFE", fill_type="solid"),
                "font": Font(name="Segoe UI", size=10, bold=True, color="1E40AF")
            },
            "Manuel": {
                "fill": PatternFill(start_color="F3E8FF", end_color="F3E8FF", fill_type="solid"),
                "font": Font(name="Segoe UI", size=10, bold=True, color="6B21A8")
            }
        }

        columns = [
            ("student_no", "Öğrenci No", Alignment(horizontal="center", vertical="center")),
            ("full_name", "Adı Soyadı", Alignment(horizontal="left", vertical="center")),
            ("class_name", "Sınıf", Alignment(horizontal="center", vertical="center")),
            ("date", "Tarih", Alignment(horizontal="center", vertical="center")),
            ("review_status", "Durum", Alignment(horizontal="center", vertical="center")),
            ("first_seen_time", "İlk Görülme", Alignment(horizontal="center", vertical="center")),
            ("last_seen_time", "Son Görülme", Alignment(horizontal="center", vertical="center")),
            ("total_sightings", "Görülme Sayısı", Alignment(horizontal="center", vertical="center")),
            ("average_match_score", "Ortalama Skor", Alignment(horizontal="center", vertical="center")),
            ("notes", "Notlar", Alignment(horizontal="left", vertical="center"))
        ]
        num_cols = len(columns)

        # 1. Satır: Ana Başlık Bandı
        ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=num_cols)
        title_cell = ws.cell(row=1, column=1, value=title)
        title_cell.font = Font(name="Segoe UI", size=14, bold=True, color="FFFFFF")
        title_cell.fill = PatternFill(start_color=navy_dark, end_color=navy_dark, fill_type="solid")
        title_cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.row_dimensions[1].height = 36

        # 2. Satır: Özet Bilgi Bandı
        ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=num_cols)
        summary_cell = ws.cell(row=2, column=1)
        if summary_stats:
            tot = summary_stats.get("total_students", len(records))
            pres = summary_stats.get("present_count", 0)
            late = summary_stats.get("late_count", 0)
            absent = summary_stats.get("absent_count", 0)
            exc = summary_stats.get("excused_count", 0)
            rate = summary_stats.get("attendance_rate", 0.0)
            cls_name = summary_stats.get("class_name", "Tüm Sınıflar")
            summary_text = (
                f"Sınıf: {cls_name}  |  Toplam: {tot}  |  Katılan: {pres}  |  "
                f"Geç Kalan: {late}  |  Gelmeyen: {absent}  |  İzinli: {exc}  |  "
                f"Katılım Oranı: %{rate}"
            )
        else:
            summary_text = f"Toplam Kayıt: {len(records)}"

        summary_cell.value = summary_text
        summary_cell.font = Font(name="Segoe UI", size=10, bold=True, color="334155")
        summary_cell.fill = PatternFill(start_color=gray_summary, end_color=gray_summary, fill_type="solid")
        summary_cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.row_dimensions[2].height = 24

        # 3. Satır: Tablo Sütun Başlıkları
        header_row = 4
        ws.row_dimensions[header_row].height = 26
        header_font = Font(name="Segoe UI", size=10, bold=True, color="FFFFFF")
        header_fill = PatternFill(start_color=blue_header, end_color=blue_header, fill_type="solid")

        for col_idx, (_, col_title, align) in enumerate(columns, start=1):
            cell = ws.cell(row=header_row, column=col_idx, value=col_title)
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            cell.border = grid_border

        # 4. Veri Satırları
        current_row = header_row + 1
        regular_font = Font(name="Segoe UI", size=10, color="0F172A")

        for rec in records:
            ws.row_dimensions[current_row].height = 22
            status_val = rec.get("review_status", "Geldi")

            for col_idx, (col_key, _, align) in enumerate(columns, start=1):
                raw_val = rec.get(col_key, "")

                # Değer biçimlendirmeleri
                if col_key == "average_match_score":
                    if isinstance(raw_val, (int, float)) and raw_val > 0:
                        val_str = f"{raw_val:.3f}"
                    else:
                        val_str = "-"
                elif col_key == "student_no":
                    val_str = str(raw_val) if raw_val not in (None, "") else "-"
                elif col_key in ("first_seen_time", "last_seen_time"):
                    val_str = str(raw_val) if raw_val not in (None, "") else "--:--:--"
                else:
                    val_str = str(raw_val) if raw_val is not None else ""

                cell = ws.cell(row=current_row, column=col_idx, value=val_str)
                cell.alignment = align
                cell.border = grid_border
                cell.font = regular_font

                # Durum sütunu renklendirme
                if col_key == "review_status" and status_val in status_styles:
                    cell.fill = status_styles[status_val]["fill"]
                    cell.font = status_styles[status_val]["font"]

            current_row += 1

        # Sütun Genişliklerini Otomatik Ayarla
        for col_idx, (col_key, col_title, _) in enumerate(columns, start=1):
            col_letter = get_column_letter(col_idx)
            max_len = len(col_title)
            for row in range(header_row + 1, current_row):
                cell_val = str(ws.cell(row=row, column=col_idx).value or "")
                if len(cell_val) > max_len:
                    max_len = len(cell_val)
            ws.column_dimensions[col_letter].width = max(max_len + 4, 12)

        wb.save(target_path)
        logger.info(f"Excel yoklama raporu başarıyla oluşturuldu: {target_path}")
        return target_path

    def export_attendance_to_csv(
        self,
        records: List[Dict[str, Any]],
        filename_or_path: str
    ) -> str:
        """
        Yoklama kayıtlarını Türkçe karakter uyumlu (UTF-8 BOM - utf-8-sig) CSV dosyasına yazar.
        Windows Excel'de açıldığında Türkçe karakterler (ğ, ü, ş, ı, ö, ç, İ) bozulmaz.
        """
        target_path = self._resolve_output_path(filename_or_path, ".csv")

        import csv

        fieldnames = [
            "Öğrenci No", "Adı Soyadı", "Sınıf", "Tarih", "Durum",
            "İlk Görülme", "Son Görülme", "Görülme Sayısı", "Ortalama Skor", "Notlar"
        ]

        with open(target_path, "w", newline="", encoding="utf-8-sig") as csvfile:
            writer = csv.writer(csvfile, delimiter=";")
            writer.writerow(fieldnames)

            for rec in records:
                score = rec.get("average_match_score", 0.0)
                score_str = f"{score:.3f}" if isinstance(score, (int, float)) and score > 0 else "-"
                writer.writerow([
                    rec.get("student_no") or "-",
                    rec.get("full_name") or "-",
                    rec.get("class_name") or "-",
                    rec.get("date") or "-",
                    rec.get("review_status") or "-",
                    rec.get("first_seen_time") or "--:--:--",
                    rec.get("last_seen_time") or "--:--:--",
                    rec.get("total_sightings", 0),
                    score_str,
                    rec.get("notes") or ""
                ])

        logger.info(f"CSV yoklama raporu başarıyla oluşturuldu: {target_path}")
        return target_path
