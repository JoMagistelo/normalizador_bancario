import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import cv2
import fitz
import numpy as np

from bbva_alignment import _render, choose_bbva_alignment
from normalizador_pdf_bancario import export_pdf


def synthetic_page(doc, table_y=96, body="PAGO PRUEBA A", logo=True):
    p = doc.new_page(width=612, height=792)
    if logo:
        p.insert_text((27, 59), "BBVA", fontname="hebo", fontsize=40)
    p.draw_rect(fitz.Rect(332, table_y, 599, table_y+34), color=(0,0,0), width=.7)
    p.draw_rect(fitz.Rect(332, table_y, 465, table_y+34), color=(0,0,0),
                fill=(.75,.75,.75), width=.7)
    p.draw_line((332, table_y+17), (599, table_y+17), width=.7)
    p.insert_text((335, table_y+11), "No. de Cuenta", fontsize=9)
    p.insert_text((335, table_y+28), "No. de Cliente", fontsize=9)
    p.insert_text((500, table_y+11), "0000000000", fontsize=9)
    p.insert_text((500, table_y+28), "00000000", fontsize=9)
    for y in range(200,700,18):
        p.insert_text((30,y), body, fontsize=10)
    p.insert_text((20,765), "BBVA DOCUMENTO SINTETICO", fontsize=9)
    return p


def raster_scan(page, angle=0):
    image = _render(page)
    h,w = image.shape
    forward = cv2.getRotationMatrix2D((w/2,h/2), angle, .92)
    forward[:,2] += np.array([-12,18])
    warped = cv2.warpAffine(image, forward, (w,h), borderValue=255)
    ok,png = cv2.imencode(".png", warped)
    assert ok
    scan = fitz.open()
    p = scan.new_page(width=612,height=792)
    p.insert_image(p.rect, stream=png.tobytes())
    return scan


class StructuralAlignmentTests(unittest.TestCase):
    def test_content_independence_and_rotation(self):
        with fitz.open() as ref, fitz.open() as original:
            synthetic_page(ref)
            synthetic_page(original, body="OTRA OPERACION 54321")
            with raster_scan(original[0], angle=1.5) as scan:
                for rotation in (0,90,180,270):
                    with self.subTest(rotation=rotation):
                        scan[0].set_rotation(rotation)
                        result,index = choose_bbva_alignment(ref, scan[0], 0)
                        self.assertEqual(index,0)
                        self.assertAlmostEqual(result.scale,100/.92,delta=1.0)
                        expected = (rotation-1.5+180)%360-180
                        diff = (result.angle-expected+180)%360-180
                        self.assertLess(abs(diff),.5)
                        self.assertGreaterEqual(result.edge_score,.88)

    def test_alternative_reference_geometry(self):
        with fitz.open() as ref, fitz.open() as original:
            synthetic_page(ref, table_y=70)
            synthetic_page(ref, table_y=110)
            synthetic_page(original, table_y=110, body="OTRO MOVIMIENTO")
            with raster_scan(original[0]) as scan:
                result,index = choose_bbva_alignment(ref,scan[0],0)
                self.assertEqual(index,1)

    def test_missing_logo_rejected(self):
        with fitz.open() as ref, fitz.open() as original:
            synthetic_page(ref)
            synthetic_page(original, logo=False)
            with raster_scan(original[0]) as scan:
                with self.assertRaises(ValueError):
                    choose_bbva_alignment(ref,scan[0],0)

    def test_export_rotation_metadata_matches_registration(self):
        with fitz.open() as ref, fitz.open() as original, TemporaryDirectory() as tmp:
            synthetic_page(ref)
            synthetic_page(original, body="CONTENIDO SINTETICO DISTINTO")
            with raster_scan(original[0], angle=1.5) as scan:
                for rotation in (0,90,180,270):
                    with self.subTest(rotation=rotation):
                        scan[0].set_rotation(rotation)
                        alignment,index = choose_bbva_alignment(ref,scan[0],0)
                        target = Path(tmp) / f"rot-{rotation}.pdf"
                        export_pdf(scan, ref, {"Portada":[100,100,0,0], "Resto":[100,100,0,0]},
                                   str(target), per_page=True,
                                   page_params={0:alignment.values},
                                   reference_pages={0:index})
                        self.assertEqual(scan[0].rotation, rotation)
                        with fitz.open(target) as output:
                            corrected,_ = choose_bbva_alignment(ref,output[0],0)
                            self.assertAlmostEqual(corrected.scale,100,delta=1)
                            self.assertLess(abs(corrected.angle),.5)
                            self.assertLess(abs(corrected.dx_mm),1)
                            self.assertLess(abs(corrected.dy_mm),1)


if __name__ == "__main__":
    unittest.main()
