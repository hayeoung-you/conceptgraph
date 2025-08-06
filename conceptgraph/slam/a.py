import cv2
import numpy as np

# 캔버스 생성
canvas = np.ones((600, 800, 3), dtype=np.uint8) * 255

drawing = False
ix, iy = -1, -1
rect_canvas = canvas.copy()

# 마우스 이벤트 처리 함수
def draw_rectangle(event, x, y, flags, param):
    global ix, iy, drawing, rect_canvas

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        ix, iy = x, y

    elif event == cv2.EVENT_MOUSEMOVE:
        if drawing:
            # 현재까지 그린 사각형을 지우기 위해 원본 캔버스 복사
            rect_canvas = canvas.copy()
            cv2.rectangle(rect_canvas, (ix, iy), (x, y), (255, 0, 0), 2)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        cv2.rectangle(canvas, (ix, iy), (x, y), (255, 0, 0), 2)
        rect_canvas = canvas.copy()

# 창과 콜백 설정
cv2.namedWindow("BBox Painter")
cv2.setMouseCallback("BBox Painter", draw_rectangle)

while True:
    cv2.imshow("BBox Painter", rect_canvas)
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC로 종료
        break

cv2.destroyAllWindows()
