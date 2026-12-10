탭 3 "AMR · 컨베이어" 사용법
================================

[파일] 이격검사_소스 폴더에 넣기 (기존 두 파일은 덮어쓰기)
  car_inspect_gap_gui.py   (수정) 탭 3 추가, 탭 3 설정도 gap_gui_settings.json 에 저장
  plc_auto.py              (수정) McClient 에 lock 추가 — 탭 1과 탭 3이 같은 PLC 연결을 씀
  amr_auto.py              (새 파일) M2500~M2502 흐름 + 아두이노 시리얼
  amr_tab.py               (새 파일) 탭 3 화면
  amr_conveyor\amr_conveyor.ino   아두이노 UNO R4 WiFi 스케치 (폴더째로 Arduino IDE에서 열기)
  자동 생성: amr_log\날짜.txt (아두이노·ARCL 원문까지 전부)

[처음 한 번]
  python -m pip install pyserial

[아두이노]
  - 스케치 위쪽 "설정": Wi-Fi 이름/비번, AMR IP, ARCL 포트(7171)/비번 입력 후 업로드
    (MobilePlanner > Config > Robot Interface > ARCL server setup 에서 확인)
  - Omron 맵에 Goal "robot2" 가 있어야 함 (대소문자 같게)
  - 배선된 그대로 극성만 확인:
      CONV_ACTIVE_HIGH  : D10 HIGH 일 때 정회전이면 true
      SENSOR_ACTIVE_LOW : 차가 감지될 때 D8 이 0V 면 true
    시리얼 모니터(115200, LF)에서 CONV 15000 → 손으로 센서 가리기 → CONV DONE 이 오면 맞음
  - 시험 후 시리얼 모니터를 닫아야 탭 3이 COM 포트를 열 수 있음

[실행 순서]
  1) python car_inspect_gap_gui.py
  2) 탭 1 [PLC 자동 검사 시작]   ← 탭 3은 이 연결을 같이 씀 (PLC 설정 변경 없음)
  3) 탭 3: 아두이노 COM 선택 → [아두이노 연결] → Wi-Fi / Omron ARCL 표시등이 초록인지 확인
  4) 탭 3 [▶ 자동 시작]
  * 이격 검사 없이 AMR만 돌리려면 탭 3 PLC를 "별도 연결"로 바꾸고 다른 포트 사용
    (GX Works2 오픈 설정에 TCP / MC 프로토콜 / 포트 6001 등 한 줄 추가 필요)

[흐름]
  대기 ─M2500 ON→ AMR robot2 이동 ─도착→ M2501 ON, 적재 대기 ─M2502 ON→ D10 정회전
       ─D8 ON→ 정지, 완료 ─M2500 OFF→ M2501 OFF, 대기
  - 이동 중 M2500 OFF → AMR 정지, 대기로
  - M2501 은 M2500 이 ON 인 동안 계속 ON (PLC가 M2500 을 끄면 PC가 끔)
  - 에러: AMR 이동 실패 / 컨베이어 시간 초과(D8 안 들어옴) / 아두이노 응답 없음 / USB 끊김
          → 에러 비트 칸을 채웠으면 그 비트 ON. M2500 OFF 또는 [리셋]으로 해제
  - 컨베이어 완료·에러 비트는 선택 (빈칸이면 안 씀)
  - PLC 쓰기가 실패하면 다음 주기에 다시 씀
  - 아래 로그창에는 상태 변화·에러만 [AMR] 로 표시, 아두이노/ARCL 원문은 탭 3 로그에


D2 포토센서

