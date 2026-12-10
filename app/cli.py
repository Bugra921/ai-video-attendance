"""
Komut Satırı Arayüzü Modülü (app/cli.py)
AI Destekli Video Yoklama Sistemi'nin grafik arayüz (GUI) olmadan,
terminal veya zamanlanmış görevler (Windows Görev Zamanlayıcı) üzerinden
yüz indeksleme, video tarama, yoklama oluşturma, rapor dışa aktarma ve
KVKK bakım işlemlerini çalıştırmasını sağlar.
"""

import os
import sys
import json
import logging
import argparse
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional

from app.database import Database
from app.student_indexer import StudentIndexer
from app.face_detector import FaceDetector
from app.face_quality import FaceQualityAssessor
from app.face_recognizer import FaceRecognizer, FaceMatcher
from app.unknown_manager import UnknownManager
from app.face_tracker import FaceTracker
from app.attendance_service import AttendanceService
from app.report_exporter import ReportExporter
from app.video_scanner import VideoReader, calculate_file_hash, parse_video_datetime
from app.maintenance import MaintenanceManager

logger = logging.getLogger("cli")


def load_config(config_path: str = "config.json") -> Dict[str, Any]:
    """Yapılandırma dosyasını yükler."""
    if os.path.exists(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Uyarı: Yapılandırma dosyası okunamadı ({e}), varsayılanlar kullanılacak.")
    return {}


class HeadlessVideoScanner:
    """Grafik arayüz (Qt) gerektirmeyen, konsol üzerinden çalışan video tarayıcı."""

    def __init__(self, db: Database, config: Dict[str, Any]):
        self.db = db
        self.config = config

        models_dir = self.config.get("paths", {}).get("models_dir", "models")
        yunet_path = self.config.get("paths", {}).get("yunet_model", os.path.join(models_dir, "face_detection_yunet_2023mar.onnx"))
        sface_path = self.config.get("paths", {}).get("sface_model", os.path.join(models_dir, "face_recognition_sface_2021dec.onnx"))
        det_score_th = self.config.get("detection", {}).get("score_threshold", 0.60)
        min_size = self.config.get("detection", {}).get("min_face_size_pixels", 30)
        blur_th = self.config.get("detection", {}).get("blur_threshold", 35.0)
        cosine_th = self.config.get("recognition", {}).get("cosine_threshold", 0.363)
        ambiguity_margin = self.config.get("recognition", {}).get("ambiguity_margin", 0.05)

        self.face_detector = FaceDetector(model_path=yunet_path, score_threshold=det_score_th)
        self.quality_assessor = FaceQualityAssessor(min_size=min_size, blur_threshold=blur_th)
        self.face_recognizer = FaceRecognizer(model_path=sface_path, cosine_threshold=cosine_th)
        self.face_matcher = FaceMatcher(
            recognizer=self.face_recognizer,
            db=self.db,
            cosine_threshold=cosine_th,
            ambiguity_margin=ambiguity_margin
        )
        unknown_dir = self.config.get("paths", {}).get("unknown_faces_dir", "unknown_faces")
        cluster_th = self.config.get("recognition", {}).get("cluster_threshold", 0.38)
        self.unknown_manager = UnknownManager(
            output_dir=unknown_dir,
            db=self.db,
            recognizer=self.face_recognizer,
            cluster_threshold=cluster_th
        )
        consec_gap = self.config.get("attendance", {}).get("consecutive_gap_sec", 2.0)
        late_th = self.config.get("attendance", {}).get("late_threshold", "09:00:00")
        self.face_tracker = FaceTracker(max_gap_sec=consec_gap)
        self.attendance_service = AttendanceService(db=self.db, late_threshold=late_th)

    def scan_videos(self, video_paths: List[str], sample_interval: Optional[float] = None) -> Dict[str, Any]:
        """Verilen video dosyalarını konsol çıktısıyla sırayla işler."""
        interval = sample_interval or self.config.get("video_scanner", {}).get("sample_interval_sec", 1.0)
        self.face_matcher.reload_known_faces()
        self.unknown_manager.reload_clusters()

        total = len(video_paths)
        processed = 0
        errors = 0
        total_detections = 0

        print(f"\n[SCAN] Toplam {total} video taranacak (Örnekleme: {interval} sn)")

        for idx, vpath in enumerate(video_paths, start=1):
            fname = os.path.basename(vpath)
            print(f"[{idx}/{total}] İşleniyor: {fname} ...", end="", flush=True)

            try:
                fhash = calculate_file_hash(vpath)
                if self.db.is_video_completed(fhash):
                    print(" (Daha önce taranmış, atlandı)")
                    processed += 1
                    continue

                rec_dt, date_src = parse_video_datetime(vpath)
                reader = VideoReader(vpath, sample_interval_sec=interval)

                v_rec = self.db.register_or_get_video(
                    file_path=vpath,
                    file_name=fname,
                    file_hash=fhash,
                    duration_sec=reader.duration_sec,
                    total_frames=reader.total_frames,
                    fps=reader.fps,
                    record_timestamp=rec_dt.strftime("%Y-%m-%d %H:%M:%S"),
                    date_source=date_src
                )
                vid_id = v_rec["id"]
                self.db.update_video_status(vid_id, "İşleniyor")

                frames_count = 0
                faces_in_video = 0

                for frame_idx, timestamp_sec, frame in reader.sample_frames():
                    frames_count += 1
                    faces = self.face_detector.detect(frame)
                    faces_in_video += len(faces)

                    for f in faces:
                        bbox = f["bbox"]
                        score = f["score"]
                        crop = self.face_detector.crop_face(frame, bbox)
                        quality = self.quality_assessor.assess(crop, bbox, f.get("landmarks"))
                        rec = self.face_matcher.identify_face(frame, f["raw_face"], quality)

                        st_id = rec.get("student_id")
                        match_sc = rec.get("match_score", 0.0)
                        status = rec.get("status", "Otomatik")

                        unknown_id = None
                        if status in ("Tanınmadı", "Belirsiz Eşleşme") and quality.get("is_acceptable", True):
                            unknown_crop = self.face_detector.crop_face(frame, bbox, margin_ratio=0.15)
                            unknown_id = self.unknown_manager.process_unknown_face(
                                face_crop=unknown_crop,
                                feature=rec.get("feature"),
                                video_id=vid_id,
                                timestamp_sec=timestamp_sec,
                                quality_score=quality["quality_score"]
                            )

                        is_consec_merged = 0
                        if st_id is not None:
                            is_consec, _ = self.face_tracker.update(st_id, True, timestamp_sec, frame_idx, match_sc)
                            is_consec_merged = 1 if is_consec else 0
                            try:
                                exact_dt = rec_dt + timedelta(seconds=timestamp_sec)
                                self.attendance_service.record_sighting(
                                    student_id=st_id,
                                    date_str=exact_dt.strftime("%Y-%m-%d"),
                                    time_str=exact_dt.strftime("%H:%M:%S"),
                                    video_id=vid_id,
                                    match_score=match_sc
                                )
                            except Exception:
                                pass
                        elif unknown_id is not None:
                            is_consec, _ = self.face_tracker.update(unknown_id, False, timestamp_sec, frame_idx, score)
                            is_consec_merged = 1 if is_consec else 0

                        self.db.save_detection(
                            video_id=vid_id,
                            timestamp_sec=timestamp_sec,
                            frame_idx=frame_idx,
                            bbox=bbox,
                            confidence=score,
                            quality_score=quality["quality_score"],
                            student_id=st_id,
                            unknown_id=unknown_id,
                            match_score=match_sc,
                            review_status=status,
                            is_consecutive_merged=is_consec_merged
                        )

                self.face_tracker.finish_video()
                self.db.update_video_status(
                    video_id=vid_id,
                    status="Tamamlandı",
                    processed_frames=frames_count,
                    detected_faces=faces_in_video
                )
                processed += 1
                total_detections += faces_in_video
                print(f" Tamamlandı ({frames_count} kare, {faces_in_video} yüz)")

            except Exception as e:
                errors += 1
                print(f" HATA: {e}")
                logger.error(f"CLI video tarama hatası ({fname}): {e}", exc_info=True)

        return {
            "total_videos": total,
            "processed_videos": processed,
            "error_videos": errors,
            "total_detections": total_detections
        }


def cmd_index_faces(args, config: Dict[str, Any], db: Database):
    """Öğrenci yüz fotoğraflarını tarar ve vektör havuzunu günceller."""
    faces_dir = args.dir or config.get("paths", {}).get("student_faces_dir", "data/ogrenci_yuzleri")
    print(f"\n[INDEX] Yüz fotoğrafları taranıyor: {faces_dir}")

    indexer = StudentIndexer(
        db=db,
        yunet_model_path=config.get("paths", {}).get("yunet_model", "models/face_detection_yunet_2023mar.onnx"),
        sface_model_path=config.get("paths", {}).get("sface_model", "models/face_recognition_sface_2021dec.onnx"),
        score_threshold=config.get("detection", {}).get("score_threshold", 0.60),
        min_face_size=config.get("detection", {}).get("min_face_size_pixels", 30),
        blur_threshold=config.get("detection", {}).get("blur_threshold", 35.0)
    )

    stats = indexer.index_all_students(faces_dir)
    print("\n--- İndeksleme Sonucu ---")
    print(f"Taranan Öğrenci Klasörü: {stats['students_indexed']}")
    print(f"Çıkarılan Yüz Vektörü:   {stats['encodings_saved']}")
    if stats["warnings"]:
        print(f"Uyarı Sayısı:            {len(stats['warnings'])}")
        for w in stats["warnings"][:5]:
            print(f"  - {w}")
    print("İşlem tamamlandı.")


def cmd_scan(args, config: Dict[str, Any], db: Database):
    """Belirtilen klasördeki veya tekil video dosyasını tarar."""
    target = args.path
    if not os.path.exists(target):
        print(f"Hata: Yol bulunamadı: {target}")
        sys.exit(1)

    supported_exts = tuple(config.get("video_scanner", {}).get("supported_extensions", [".mp4", ".avi", ".mkv", ".mov"]))
    video_files = []

    if os.path.isdir(target):
        for root, _, files in os.walk(target):
            for f in files:
                if f.lower().endswith(supported_exts):
                    video_files.append(os.path.join(root, f))
    else:
        if target.lower().endswith(supported_exts):
            video_files.append(target)

    if not video_files:
        print(f"Uyarı: {target} içinde desteklenen video dosyası bulunamadı.")
        return

    scanner = HeadlessVideoScanner(db, config)
    res = scanner.scan_videos(video_files, sample_interval=args.interval)
    print("\n--- Tarama Özeti ---")
    print(f"İşlenen Video:  {res['processed_videos']} / {res['total_videos']}")
    print(f"Hatalı Video:   {res['error_videos']}")
    print(f"Toplam Tespit:  {res['total_detections']}")


def cmd_attendance(args, config: Dict[str, Any], db: Database):
    """Günlük yoklamayı hesaplar veya listeler."""
    date_str = args.date or datetime.now().strftime("%Y-%m-%d")
    service = AttendanceService(db=db, late_threshold=config.get("attendance", {}).get("late_threshold", "09:00:00"))

    if args.recalculate:
        print(f"[ATTENDANCE] {date_str} tarihli yoklama tespitlerden yeniden hesaplanıyor...")
        records = service.generate_daily_attendance(date_str, class_filter=args.class_name, force_recalculate=True)
    else:
        records = service.get_daily_attendance(date_str, class_filter=args.class_name)
        if not records:
            print(f"[ATTENDANCE] {date_str} için kayıt bulunamadı. Otomatik hesaplanıyor...")
            records = service.generate_daily_attendance(date_str, class_filter=args.class_name)

    print(f"\n--- {date_str} GÜNLÜK YOKLAMA LİSTESİ ({len(records)} Öğrenci) ---")
    header_fmt = "{:<8} {:<24} {:<8} {:<12} {:<10} {:<10} {:<6}"
    row_fmt    = "{:<8} {:<24} {:<8} {:<12} {:<10} {:<10} {:<6}"

    print(header_fmt.format("No", "Adı Soyadı", "Sınıf", "Durum", "İlk Saat", "Son Saat", "Tespit"))
    print("-" * 80)
    for r in records:
        print(row_fmt.format(
            r.get("student_no") or "-",
            (r.get("full_name") or "-")[:22],
            r.get("class_name") or "-",
            r.get("review_status") or "-",
            r.get("first_seen_time") or "--:--:--",
            r.get("last_seen_time") or "--:--:--",
            r.get("total_sightings", 0)
        ))

    summary = service.get_attendance_summary(date_str, class_filter=args.class_name)
    print("-" * 80)
    print(f"Toplam: {summary['total_students']} | Geldi: {summary['present_count']} | "
          f"Geç Kaldı: {summary['late_count']} | Gelmeyen: {summary['absent_count']} | "
          f"Katılım: %{summary['attendance_rate']}")


def cmd_export(args, config: Dict[str, Any], db: Database):
    """Yoklama raporlarını Excel ve/veya CSV olarak kaydeder."""
    service = AttendanceService(db=db)
    reports_dir = config.get("paths", {}).get("reports_dir", "reports")
    exporter = ReportExporter(output_dir=reports_dir)

    if args.start_date and args.end_date:
        records = service.get_date_range_attendance(args.start_date, args.end_date, class_filter=args.class_name)
        title = f"YOKLAMA RAPORU ({args.start_date} - {args.end_date})"
        base_name = f"yoklama_{args.start_date}_{args.end_date}"
    else:
        date_str = args.date or datetime.now().strftime("%Y-%m-%d")
        records = service.get_daily_attendance(date_str, class_filter=args.class_name)
        if not records:
            records = service.generate_daily_attendance(date_str, class_filter=args.class_name)
        title = f"GÜNLÜK YOKLAMA RAPORU ({date_str})"
        base_name = f"yoklama_{date_str}"

    if not records:
        print("Uyarı: Dışa aktarılacak kayıt bulunamadı.")
        return

    summary = {
        "total_students": len(records),
        "present_count": sum(1 for r in records if r.get("review_status") == "Geldi"),
        "late_count": sum(1 for r in records if r.get("review_status") == "Geç Kaldı"),
        "absent_count": sum(1 for r in records if r.get("review_status") == "Gelmeyen"),
        "excused_count": sum(1 for r in records if r.get("review_status") in ("İzinli", "Manuel")),
        "class_name": args.class_name or "Tüm Sınıflar"
    }
    att_cnt = summary["present_count"] + summary["late_count"]
    summary["attendance_rate"] = round((att_cnt / len(records) * 100.0), 1) if records else 0.0

    if args.excel:
        xl_path = args.excel if args.excel.endswith(".xlsx") else f"{args.excel}.xlsx"
        out_xl = exporter.export_attendance_to_excel(records, xl_path, summary_stats=summary, title=title)
        print(f"[OK] Excel raporu kaydedildi: {out_xl}")

    if args.csv:
        csv_path = args.csv if args.csv.endswith(".csv") else f"{args.csv}.csv"
        out_csv = exporter.export_attendance_to_csv(records, csv_path)
        print(f"[OK] CSV raporu kaydedildi: {out_csv}")

    if not args.excel and not args.csv:
        # Varsayılan olarak her ikisini reports klasörüne kaydet
        out_xl = exporter.export_attendance_to_excel(records, f"{base_name}.xlsx", summary_stats=summary, title=title)
        out_csv = exporter.export_attendance_to_csv(records, f"{base_name}.csv")
        print(f"[OK] Excel: {out_xl}")
        print(f"[OK] CSV:   {out_csv}")


def cmd_maintenance(args, config: Dict[str, Any], db: Database):
    """KVKK veri saklama temizliği ve veritabanı optimizasyonu yürütür."""
    manager = MaintenanceManager(db=db, config=config)

    print("\n--- Sistem Bakım ve KVKK Yönetimi ---")
    if args.check_integrity:
        integ = manager.check_integrity()
        status = "BAŞARILI (Bütünlük Tam)" if integ["is_ok"] else f"UYARI: {integ['messages']}"
        print(f"Veritabanı Bütünlük Kontrolü: {status}")

    if args.clean_orphans:
        cleaned = manager.clean_orphaned_face_images()
        print(f"Silinen Artık Bilinmeyen Yüz Fotoğrafı: {cleaned}")

    days = args.days if args.days is not None else manager.retention_days
    res = manager.run_retention_cleanup(days=days)
    print(f"\nSaklama Eşiği:                  {res['retention_days']} gün (Eşik Tarihi: {res['cutoff_date']})")
    print(f"Silinen Eski Tespit Kaydı:     {res['deleted_detections']}")
    print(f"Silinen Bilinmeyen Kişi:       {res['deleted_unknowns']}")
    print(f"Silinen Yüz Fotoğraf Dosyası:  {res['deleted_face_files']}")
    print(f"Kazanılan Disk Alanı:          {res['space_saved_bytes']} bayt")
    print("Bakım işlemi başarıyla tamamlandı.")


def build_cli_parser() -> argparse.ArgumentParser:
    """CLI argüman ayrıştırıcısını kurar."""
    parser = argparse.ArgumentParser(
        prog="yoklama",
        description="AI Destekli Video Tabanlı Yoklama Sistemi - Komut Satırı Arayüzü (CLI)"
    )
    parser.add_argument("--config", default="config.json", help="Yapılandırma dosyası yolu")
    parser.add_argument("--db", default="data/yoklama.db", help="SQLite veritabanı yolu")

    subparsers = parser.add_subparsers(dest="command", help="Kullanılabilir komutlar")

    # 1. index-faces
    p_idx = subparsers.add_parser("index-faces", help="Öğrenci fotoğraflarından yüz vektörlerini indeksle")
    p_idx.add_argument("--dir", default=None, help="Öğrenci klasörlerinin bulunduğu ana dizin")

    # 2. scan
    p_scan = subparsers.add_parser("scan", help="Video klasörünü veya dosyasını tara")
    p_scan.add_argument("path", help="Taranacak video dosyası veya video klasörü yolu")
    p_scan.add_argument("--interval", type=float, default=None, help="Kare örnekleme aralığı (saniye)")

    # 3. attendance
    p_att = subparsers.add_parser("attendance", help="Günlük yoklama durumunu listele veya hesapla")
    p_att.add_argument("--date", default=None, help="Yoklama tarihi (YYYY-MM-DD)")
    p_att.add_argument("--class-name", default=None, help="Sınıf filtresi (örn: 10-A)")
    p_att.add_argument("--recalculate", action="store_true", help="Tespit kayıtlarından zorla yeniden hesapla")

    # 4. export
    p_exp = subparsers.add_parser("export", help="Yoklama raporlarını Excel ve/veya CSV olarak dışa aktar")
    p_exp.add_argument("--date", default=None, help="Günlük rapor tarihi (YYYY-MM-DD)")
    p_exp.add_argument("--start-date", default=None, help="Aralık başlangıç tarihi")
    p_exp.add_argument("--end-date", default=None, help="Aralık bitiş tarihi")
    p_exp.add_argument("--class-name", default=None, help="Sınıf filtresi")
    p_exp.add_argument("--excel", default=None, help="Excel çıktı dosya adı/yolu")
    p_exp.add_argument("--csv", default=None, help="CSV çıktı dosya adı/yolu")

    # 5. maintenance
    p_maint = subparsers.add_parser("maintenance", help="KVKK veri saklama temizliği ve VACUUM optimizasyonu")
    p_maint.add_argument("--days", type=int, default=None, help="Saklama süresi (gün)")
    p_maint.add_argument("--clean-orphans", action="store_true", help="Artık yüz dosyalarını temizle")
    p_maint.add_argument("--check-integrity", action="store_true", help="Veritabanı bütünlük kontrolü yap")

    return parser


def run_cli(args_list: Optional[List[str]] = None):
    """CLI komutunu çalıştırır."""
    parser = build_cli_parser()
    args = parser.parse_args(args_list)

    if not args.command:
        parser.print_help()
        return

    config = load_config(args.config)
    db_path = args.db or config.get("paths", {}).get("database_path", "data/yoklama.db")
    os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
    db = Database(db_path=db_path)

    if args.command == "index-faces":
        cmd_index_faces(args, config, db)
    elif args.command == "scan":
        cmd_scan(args, config, db)
    elif args.command == "attendance":
        cmd_attendance(args, config, db)
    elif args.command == "export":
        cmd_export(args, config, db)
    elif args.command == "maintenance":
        cmd_maintenance(args, config, db)


if __name__ == "__main__":
    run_cli()
