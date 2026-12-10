MODULE MainModule
	CONST robtarget Home:=[[410.11,-12.20,539.22],[2.48979E-07,0.83591,0.548866,-1.92623E-06],[-1,-1,1,0],[9E+09,9E+09,9E+09,9E+09,9E+09,9E+09]];
	TASK PERS tooldata TF_gripper:=[TRUE,[[-3.2051,0.226702,194.359],[1,0,0,0]],[0.3,[6.8,0,180.3],[1,0,0,0],0,0,0]];
	CONST robtarget Pick_Bottom:=[[613.95,-498.67,194.69],[0.00108307,-0.826404,-0.563034,0.00690831],[-1,-1,0,0],[9E+09,9E+09,9E+09,9E+09,9E+09,9E+09]];
	CONST robtarget Assy_Bottom:=[[441.92,-0.26,148.17],[0.00104637,-0.828623,-0.559763,0.00692236],[0,-1,1,0],[9E+09,9E+09,9E+09,9E+09,9E+09,9E+09]];
	CONST robtarget Pick_Top:=[[607.17,448.70,182.49],[0.00101697,-0.830489,-0.556991,0.00691988],[0,0,1,0],[9E+09,9E+09,9E+09,9E+09,9E+09,9E+09]];
	CONST robtarget Inspect:=[[-16.26,-315.48,244.75],[1.57082E-05,-0.810825,-0.585289,-1.15143E-05],[-2,-1,0,0],[9E+09,9E+09,9E+09,9E+09,9E+09,9E+09]];
	CONST robtarget Inspect_Pass:=[[375.89,-323.47,536.09],[3.43884E-05,-0.816733,-0.577016,1.46239E-05],[-1,-1,0,0],[9E+09,9E+09,9E+09,9E+09,9E+09,9E+09]];
	CONST robtarget NG_Pass:=[[349.76,277.53,442.32],[6.38112E-06,-0.817011,-0.576622,-9.68581E-05],[0,0,1,0],[9E+09,9E+09,9E+09,9E+09,9E+09,9E+09]];
	CONST robtarget Assy_Top:=[[441.03,3.74,192.53],[2.85843E-05,-0.820081,-0.572247,9.22515E-06],[0,0,1,0],[9E+09,9E+09,9E+09,9E+09,9E+09,9E+09]];
    CONST robtarget pNG:=[[9.81,478.49,233.53],[5.18521E-06,-0.22264,-0.974901,-2.84456E-05],[0,-1,1,0],[9E+09,9E+09,9E+09,9E+09,9E+09,9E+09]];
    CONST robtarget Pick_Assy_Complete:=[[564.96,1.87,192.51],[0.0255421,-0.816126,-0.576601,0.0285883],[0,0,1,0],[9E+09,9E+09,9E+09,9E+09,9E+09,9E+09]];
    VAR bool trash := FALSE;
    VAR intnum interrupt_sign;
	! amr_con = AMR conveyor load (place) position, taught at the ArUco teach position. ArUco dx/dy/dth are added to this
	CONST robtarget amr_con:=[[797.26,-78.29,235.05],[3.28371E-06,0.984494,-0.175416,-4.88797E-05],[-1,0,2,0],[9E+09,9E+09,9E+09,9E+09,9E+09,9E+09]];
	CONST robtarget test_home:=[[460.39,-17.40,314.14],[0.000142069,-0.80166,-0.59778,-2.65078E-05],[-1,0,1,0],[9E+09,9E+09,9E+09,9E+09,9E+09,9E+09]];

    ! ===== ArUco position correction (PC aruco_align.py, port 5000) =====
    ! ARU_PC_IP = inspection PC running the GUI (tab 3 robot server)
    LOCAL CONST string ARU_PC_IP := "192.168.3.112";
    LOCAL CONST num ARU_PC_PORT := 5000;
    LOCAL CONST num ARU_LIM_MM := 30;
    LOCAL CONST num ARU_LIM_DEG := 10;
    LOCAL VAR socketdev aruSock;
    LOCAL VAR num aruDx := 0;
    LOCAL VAR num aruDy := 0;
    LOCAL VAR num aruDth := 0;
    LOCAL VAR robtarget pConTgt;
    
   

    
PROC main()
    
        CONNECT interrupt_sign WITH E_STOP; 
        ISignalDI di09_interrupt, high, interrupt_sign; 
        IWatch interrupt_sign;
    
        AccSet 1, 1;
        MoveJ Home, v200, z30, TF_gripper;

        WHILE TRUE DO
            
            !assemble car frame
            IF di02_part_arrive = 1 THEN
                ! btm frame pick 
                MoveL Offs(Pick_Bottom,0,0,200), v500, z5, TF_gripper;
                grip_on;
                MoveL Pick_Bottom, v30, fine, TF_gripper;
                grip_off;
                MoveL Offs(Pick_Bottom,0,0,80), v500, z5, TF_gripper;
                
                ! move btm frame on assemble table 
                MoveL Offs(Assy_Bottom,0,0,80), v500, z5, TF_gripper;
                MoveL Assy_Bottom, v30, fine, TF_gripper;
                grip_on;
                MoveL Offs(Assy_Bottom,0,0,80), v500, z5, TF_gripper;
                grip_off;
                
                ! top frame pick
                MoveL Offs(Pick_Top,0,0,120), v500, z5, TF_gripper;
                grip_on;
                MoveL Pick_Top, v30, fine, TF_gripper;
                grip_off;
                MoveL Offs(Pick_Top,0,0,120), v500, z5, TF_gripper;
                
                ! assemble with btm frame
                MoveL Offs(Assy_Top,0,0,80), v500, z5, TF_gripper;
                MoveL Assy_Top, v30, fine, TF_gripper;
                grip_on;
                MoveL Offs(Assy_Top,0,0,80), v500, z5, TF_gripper;
                grip_off;
                
                ! move home
                MoveJ Home, v200, z30, TF_gripper;
                
                !send assy complete signal to plc ( 2sec)    
                PulseDO\PLength:=2, do05_assy_complete;
            ENDIF
            
            IF di11_move_testtable = 1 THEN
                ! If robot got signal - pick assy_complete 
                MoveL Offs(Assy_Top,0,0,200), v500, z5, TF_gripper;
                grip_on;
                MoveL Assy_Top, v100, fine, TF_gripper;
                grip_off;
                MoveL Offs(Assy_Top,0,0,80), v500, z5, TF_gripper;
                
                !moving assy_complete to test table
                MoveJ Home, v500, z5, TF_gripper;
                MoveJ Offs(Inspect,0,0,300), v500, z5, TF_gripper;
                MoveL Inspect, v30, fine, TF_gripper;
                grip_on;
                MoveL Offs(Inspect,0,0,300), v500, z5, TF_gripper;
                grip_off;
               
                ! move home
                MoveJ Home, v200, z30, TF_gripper;
                
                !waiting place for vision result 
            ENDIF
            
            
            if di04_good_judge = 1 OR di05_NG_judge = 1 THEN
                if di05_NG_judge = 1 then
                trash := TRUE; 
                
                elseif di04_good_judge = 1 then
                trash := FALSE ; 
                
                ELSE 
                    TPErase;
                    TPWrite "Judge signal error";
                    Stop;
                ENDIF
                ! WaitTime 7;
                
                MoveL Offs(Inspect,0,0,300), v200, z5, TF_gripper;
                grip_on;
                MoveL Inspect, v100, fine, TF_gripper;
                grip_off;
                MoveJ Offs(Inspect,0,0,300), v200, z5, TF_gripper;
                MoveJ Home, v200, z5, TF_gripper;
                
                    IF trash = FALSE THEN
                        TPErase;
                        TPWrite "Move AMR";
                        MoveJ Home, v200, z5, TF_gripper;
                        MoveJ Offs(Assy_Top,0,0,80), v200, fine, TF_gripper;
                        MoveL Assy_Top, v30, fine, TF_gripper;
                        grip_on;
                        MoveJ Offs(Assy_Top,0,0,80), v200, fine, TF_gripper;
                        grip_off;
                        
                     
                    
                    ELSEIF trash = TRUE THEN
                        TPErase;
                        TPWrite "Move trash box";
                        MoveJ Home, v200, z5, TF_gripper;
                        MoveJ NG_Pass, v200, z20, TF_gripper;
                        MoveL Offs(pNG,0,0,80), v200, fine, TF_gripper;
                        MoveL pNG, v30, fine, TF_gripper;
                        grip_on;
                        grip_off;
                        MoveL Offs(pNG,0,0,80), v200, fine, TF_gripper;
                        MoveJ NG_Pass, v200, z20, TF_gripper;
                       
                    ENDIF
                MoveJ Home, v200, z30, TF_gripper;
                
                TPErase;
                TPWrite "Cycle done";
                WaitTime 5;
            ENDIF

            ! move assy_complete to AMR conveyor (ArUco corrected)
            IF di12_move_con = 1 THEN
                ! 1) measure AMR position first (arm at Home, markers not covered)
                MoveJ Home, v200, fine, TF_gripper;
                ArucoGetTarget;

                ! 2) pick assy_complete
                MoveL Offs(Assy_Top,0,0,200), v500, z5, TF_gripper;
                grip_on;
                MoveL Assy_Top, v100, fine, TF_gripper;
                grip_off;
                MoveL Offs(Assy_Top,0,0,200), v500, z5, TF_gripper;

                ! 3) place on AMR conveyor at corrected point
                MoveL Offs(pConTgt,0,0,200), v200, z5, TF_gripper;
                MoveL pConTgt, v100, fine, TF_gripper;
                grip_on;
                MoveL Offs(pConTgt,0,0,150), v100, z5, TF_gripper;
                grip_off;
                MoveJ Home, v200, z5, TF_gripper;

                ! send load complete signal to plc (2 sec)
                PulseDO\PLength:=2, do06_move_con_complete;
                TPErase;
                TPWrite "Cycle done";
                WaitTime 5;
            ENDIF
        ENDWHILE

    ENDPROC

    PROC grip_on()
        WaitTime 1;
        PulseDO\PLength:=0.2, do00_grip_on;
        WaitTime 1;

    ENDPROC


    PROC grip_off()
        WaitTime 1;
        PulseDO\PLength:=0.2, do01_grip_off;
        WaitTime 1;

    ENDPROC

    ! ===== ArUco: get corrected place point (retry, operator choice after 3 fails) =====
    PROC ArucoGetTarget()
        VAR num nTry := 0;
        VAR num ans;

        WHILE NOT ArucoReq() DO
            nTry := nTry + 1;
            IF nTry >= 3 THEN
                TPReadFK ans, "ArUco failed 3 times. Check PC / camera / marker", stEmpty, stEmpty, stEmpty, "Stop", "Retry";
                IF ans = 4 THEN
                    Stop;
                ENDIF
                nTry := 0;
            ELSE
                WaitTime 1;
            ENDIF
        ENDWHILE

        ! corrected point = amr_con + (dx, dy) + rotation dth about base Z
        pConTgt := amr_con;
        pConTgt.trans.x := amr_con.trans.x + aruDx;
        pConTgt.trans.y := amr_con.trans.y + aruDy;
        pConTgt.rot := OrientZYX(aruDth, 0, 0) * amr_con.rot;

        TPErase;
        TPWrite "ArUco dx " \Num:=aruDx;
        TPWrite "ArUco dy " \Num:=aruDy;
        TPWrite "ArUco dth " \Num:=aruDth;
    ENDPROC

    ! ===== ArUco: one request to PC. TRUE = values in aruDx/aruDy/aruDth =====
    FUNC bool ArucoReq()
        VAR string rx := "";
        VAR num p1;
        VAR num p2;
        VAR num p3;
        VAR num p4;
        VAR bool ok;

        SocketClose aruSock;
        SocketCreate aruSock;
        SocketConnect aruSock, ARU_PC_IP, ARU_PC_PORT \Time:=3;
        SocketSend aruSock \Str:="REQ\0D\0A";
        SocketReceive aruSock \Str:=rx \Time:=8;
        SocketClose aruSock;

        IF StrPart(rx, 1, 2) <> "OK" THEN
            ! NG,1 no teach / NG,2 marker-rms-shake-resolution / NG,3 over limit / NG,4 camera
            TPWrite "ArUco " + rx;
            RETURN FALSE;
        ENDIF

        p1 := StrFind(rx, 1, ",");
        p2 := StrFind(rx, p1 + 1, ",");
        p3 := StrFind(rx, p2 + 1, ",");
        p4 := StrFind(rx, p3 + 1, "\0D\0A");
        IF p3 > StrLen(rx) THEN
            TPWrite "ArUco bad reply";
            RETURN FALSE;
        ENDIF
        ok := StrToVal(StrPart(rx, p1 + 1, p2 - p1 - 1), aruDx);
        ok := ok AND StrToVal(StrPart(rx, p2 + 1, p3 - p2 - 1), aruDy);
        ok := ok AND StrToVal(StrPart(rx, p3 + 1, p4 - p3 - 1), aruDth);
        IF NOT ok THEN
            TPWrite "ArUco bad number";
            RETURN FALSE;
        ENDIF

        IF Abs(aruDx) > ARU_LIM_MM OR Abs(aruDy) > ARU_LIM_MM OR Abs(aruDth) > ARU_LIM_DEG THEN
            TPWrite "ArUco over limit";
            RETURN FALSE;
        ENDIF
        RETURN TRUE;

    ERROR
        IF ERRNO = ERR_SOCK_TIMEOUT OR ERRNO = ERR_SOCK_CLOSED THEN
            SocketClose aruSock;
            TPWrite "ArUco no reply from PC";
            RETURN FALSE;
        ENDIF
        RAISE;
    ENDFUNC
    
    TRAP E_STOP 
        VAR robtarget e_stop_pos; 
        StopMove; 
        StorePath;
        e_stop_pos:= CRobT();
        e_stop_pos.trans.z := 600;
        MoveL e_stop_pos, v150, z15, TF_gripper;
        MoveJ Home, v100, fine, TF_gripper;
        WaitDI di08_restart,1; 
        RestoPath; 
        StartMove; 
    ENDTRAP

ENDMODULE