"""
FFB CCTV Grid Scanner — Streamlit App (Streamlit Cloud compatible)
No cv2.imshow / cv2.waitKey — fully headless OpenCV only.
"""
import io, math, os, tempfile
from datetime import datetime
import cv2, numpy as np, streamlit as st
from PIL import Image
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.drawing.image import Image as XLImage
from openpyxl.utils import get_column_letter

CLASSES = ["Ripe","Underripe","Unripe","Rotten","Empty"]
C_BGR   = {"Ripe":(40,200,50),"Underripe":(20,165,255),"Unripe":(30,30,200),"Rotten":(160,20,180),"Empty":(120,120,120)}
C_HEX   = {"Ripe":"C8E6C9","Underripe":"FFF9C4","Unripe":"FFCDD2","Rotten":"E1BEE7","Empty":"ECEFF1"}
C_EM    = {"Ripe":"🟢","Underripe":"🟡","Unripe":"🔴","Rotten":"⛔","Empty":"❌"}
OIL_PEN = {"Ripe":0.0,"Underripe":0.030,"Unripe":0.120,"Rotten":0.120,"Empty":0.100}
BASIC_OER,BASIC_KER = 20.5, 5.5

def wt_class(kg):
    for lim,lbl in [(5,"< 5 kg"),(7,"5–7 kg"),(10,"7–10 kg"),(25,"10–25 kg")]:
        if kg < lim: return lbl
    return "> 25 kg"

def detect(frame,md,p2,mn,mx):
    g=cv2.GaussianBlur(cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY),(9,9),2)
    c=cv2.HoughCircles(g,cv2.HOUGH_GRADIENT,1.2,md,param1=50,param2=p2,minRadius=mn,maxRadius=mx)
    return [] if c is None else [(int(x),int(y),int(r)) for x,y,r in np.round(c[0]).astype(int)]

def classify(frame,cx,cy,r):
    h,w=frame.shape[:2]; m=np.zeros((h,w),np.uint8)
    cv2.circle(m,(cx,cy),max(1,r-3),255,-1)
    hsv=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV); roi=hsv[m==255]
    if len(roi)<10: return "Ripe",0.50
    mh,ms,mv=roi[:,0].mean(),roi[:,1].mean(),roi[:,2].mean()
    if mv<55:  return "Unripe",   min(0.90,0.60+(55-mv)/55*0.3)
    if mv<80 and ms<55: return "Rotten",0.68
    if mv>170 and ms<35: return "Empty",0.72
    of=len(roi[(roi[:,0]<22)|(roi[:,0]>155)])/len(roi)
    if of>0.30 and ms>50: return "Ripe",min(0.95,0.55+of)
    pf=len(roi[(roi[:,0]>115)&(roi[:,0]<162)&(roi[:,1]>45)])/len(roi)
    if pf>0.18: return "Underripe",min(0.85,0.55+pf)
    return "Ripe",0.55

def weight(r_px,fw,sw):
    dm=max(0.18,min(0.60,(r_px*2)/(fw/sw))); return round(2+(dm-0.18)/0.42*33,1)

def gid(cx,cy,fw,fh,gc,gr):
    return f"R{min(int(cy/fh*gr)+1,gr)}C{min(int(cx/fw*gc)+1,gc)}"

def mk_bunch(i,cx,cy,r,frame,sw,gc,gr,price):
    fw,fh=frame.shape[1],frame.shape[0]
    cls,conf=classify(frame,cx,cy,r); wkg=weight(r,fw,sw)
    pen=round(OIL_PEN[cls]*conf*100,4); goer=round(max(0,BASIC_OER-pen),2)
    prm=round(wkg/1000*price*(goer/BASIC_OER),2) if cls!="Empty" else 0.0
    mg=int(r*1.3); y0,y1=max(0,cy-mg),min(fh,cy+mg); x0,x1=max(0,cx-mg),min(fw,cx+mg)
    crop=frame[y0:y1,x0:x1]; th=cv2.resize(crop,(130,100)) if crop.size>0 else None
    return {"id":i+1,"cx":cx,"cy":cy,"r":r,"gid":gid(cx,cy,fw,fh,gc,gr),
            "cls":cls,"conf":conf,"weight_kg":wkg,"wt_class":wt_class(wkg),
            "oil_pen":pen,"graded_oer":goer,"graded_ker":BASIC_KER,"price_rm":prm,"thumb":th}

def proc_frame(frame,sw,gc,gr,md,p2,mn,mx,price):
    return [mk_bunch(i,cx,cy,r,frame,sw,gc,gr,price)
            for i,(cx,cy,r) in enumerate(detect(frame,md,p2,mn,mx))]

def proc_video(path,sw,gc,gr,md,p2,mn,mx,every=15,price=850,cb=None):
    cap=cv2.VideoCapture(path); tot=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fn=0; best_ann=None; best_n=0; seen={}
    while True:
        ok,frame=cap.read()
        if not ok: break
        fn+=1
        if fn%every!=0: continue
        bs=proc_frame(frame,sw,gc,gr,md,p2,mn,mx,price)
        if len(bs)>best_n: best_n=len(bs); best_ann=annotate(frame,bs,gc,gr)
        for b in bs:
            if b["gid"] not in seen or b["conf"]>seen[b["gid"]]["conf"]: seen[b["gid"]]=b
        if cb: cb(fn/max(tot,1))
    cap.release()
    final=list(seen.values())
    for i,b in enumerate(final): b["id"]=i+1
    return final,best_ann

def annotate(frame,bunches,gc,gr,grid=True):
    out=frame.copy(); h,w=out.shape[:2]
    if grid:
        cw,ch=w//gc,h//gr
        for c in range(1,gc): cv2.line(out,(c*cw,0),(c*cw,h),(50,50,50),1)
        for r in range(1,gr): cv2.line(out,(0,r*ch),(w,r*ch),(50,50,50),1)
        for r in range(gr):
            for c in range(gc):
                cv2.putText(out,f"R{r+1}C{c+1}",(c*cw+3,r*ch+11),cv2.FONT_HERSHEY_SIMPLEX,0.22,(55,55,55),1)
    for b in bunches:
        cx,cy,r=b["cx"],b["cy"],b["r"]; col=C_BGR[b["cls"]]
        ov=out.copy(); cv2.circle(ov,(cx,cy),r,col,-1); cv2.addWeighted(ov,0.18,out,0.82,0,out)
        cv2.circle(out,(cx,cy),r+2,(0,0,0),1); cv2.circle(out,(cx,cy),r,col,2); cv2.circle(out,(cx,cy),3,(255,255,255),-1)
        lines=[(f"#{b['id']} {b['gid']}",1.0,(255,255,255)),(b["cls"],1.0,col),
               (f"Conf:{b['conf']*100:.0f}%",0.85,(200,200,200)),(f"Wt:{b['weight_kg']:.1f}kg",0.85,(220,240,220)),
               (f"OER:{b['graded_oer']:.1f}%",0.80,(180,220,180)),(f"RM{b['price_rm']:.2f}",0.90,(80,255,120))]
        fs=0.30; lh=13; bw=100; bh=len(lines)*lh+4
        lx=max(2,min(w-bw-2,cx-bw//2)); ly=cy-r-bh-5
        if ly<2: ly=cy+r+5
        cv2.rectangle(out,(lx-2,ly-2),(lx+bw,ly+bh),(20,20,20),-1)
        cv2.rectangle(out,(lx-2,ly-2),(lx+bw,ly+bh),col,1)
        for i,(txt,sm,c2) in enumerate(lines):
            cv2.putText(out,txt,(lx+2,ly+4+i*lh),cv2.FONT_HERSHEY_SIMPLEX,fs*sm,c2,1,cv2.LINE_AA)
    n=len(bunches); tw=sum(b["weight_kg"] for b in bunches); tr=sum(b["price_rm"] for b in bunches)
    cv2.rectangle(out,(0,h-22),(w,h),(15,15,15),-1)
    cv2.putText(out,f"  Bunches:{n}  Weight:{tw:.1f}kg  Value:RM{tr:.2f}  {datetime.now().strftime('%H:%M:%S')}",
                (6,h-6),cv2.FONT_HERSHEY_SIMPLEX,0.40,(0,230,0),1)
    return out

def bgr2pil(bgr): return Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))

# ── Excel ──────────────────────────────────────────────────────
def _sd(t="thin"): return Side(style=t,color="BDBDBD")
BORD=Border(left=_sd(),right=_sd(),top=_sd(),bottom=_sd())
HFILL=PatternFill("solid",fgColor="1B5E20"); HFONT=Font(bold=True,color="FFFFFF",name="Arial",size=9)
BFONT=Font(name="Arial",size=9); TFONT=Font(name="Arial",size=14,bold=True,color="1B5E20")
SFONT=Font(name="Arial",size=8,italic=True,color="616161")
CTR=Alignment(horizontal="center",vertical="center",wrap_text=True)
LFT=Alignment(horizontal="left",vertical="center",wrap_text=True)

def _wc(ws,rc,v,font=None,fill=None,aln=None,bdr=None,fmt=None):
    c=ws[rc]; c.value=v
    if font: c.font=font
    if fill: c.fill=fill
    if aln:  c.alignment=aln
    if bdr:  c.border=bdr
    if fmt:  c.number_format=fmt

def th2xl(th):
    buf=io.BytesIO(); Image.fromarray(cv2.cvtColor(th,cv2.COLOR_BGR2RGB)).save(buf,"JPEG",quality=85); buf.seek(0); return XLImage(buf)

def build_excel(bunches,snap,meta):
    wb=Workbook(); _sum(wb,bunches,snap,meta); _det(wb,bunches); _grid(wb,bunches,meta["gc"],meta["gr"])
    buf=io.BytesIO(); wb.save(buf); buf.seek(0); return buf

def _sum(wb,bunches,snap,meta):
    ws=wb.active; ws.title="Summary"; ws.sheet_view.showGridLines=False
    for col,w in [("A",22),("B",14),("C",14),("D",14),("E",14),("F",14),("G",14),("H",14)]:
        ws.column_dimensions[col].width=w
    ws.merge_cells("A1:H1"); _wc(ws,"A1","🌴  MPOB Oil Palm FFB — CCTV Scan Report",TFONT,aln=CTR); ws.row_dimensions[1].height=32
    ws.merge_cells("A2:H2"); _wc(ws,"A2",f"Scanned:{meta['ts']}  Source:{meta['src']}  Grid:{meta['gr']}x{meta['gc']}  RM{meta['price']}/t",SFONT,aln=LFT); ws.row_dimensions[2].height=13
    ie=3
    if snap is not None:
        sw,sh=420,240; rgb=cv2.cvtColor(cv2.resize(snap,(sw,sh)),cv2.COLOR_BGR2RGB)
        buf=io.BytesIO(); Image.fromarray(rgb).save(buf,"PNG"); buf.seek(0)
        xl=XLImage(buf); xl.width=sw; xl.height=sh; ws.add_image(xl,"A4")
        for rr in range(4,4+18): ws.row_dimensions[rr].height=sh/18
        ie=22
    tw=sum(b["weight_kg"] for b in bunches); tr=sum(b["price_rm"] for b in bunches)
    rp=sum(1 for b in bunches if b["cls"]=="Ripe")/max(len(bunches),1)*100
    kr=ie+1
    for col,lbl,val,fmt in [("A","Total Bunches",len(bunches),"0"),("C","Weight(kg)",tw,"#,##0.0"),("E","Value(RM)",tr,'"RM"#,##0.00'),("G","Ripe%",rp,'0.0"%"')]:
        c2=chr(ord(col)+1); ws.merge_cells(f"{col}{kr}:{c2}{kr}"); ws.merge_cells(f"{col}{kr+1}:{c2}{kr+1}")
        _wc(ws,f"{col}{kr}",lbl,SFONT,aln=CTR); cc=ws[f"{col}{kr+1}"]; cc.value=val; cc.number_format=fmt
        cc.font=Font(name="Arial",size=20,bold=True,color="1B5E20"); cc.alignment=CTR
    ws.row_dimensions[kr].height=13; ws.row_dimensions[kr+1].height=34
    hr=kr+3; hdrs=["Class","Count","% Load","Weight(kg)","Value(RM)","Basic OER%","Oil Pen%","Graded OER%"]
    for i,h in enumerate(hdrs): _wc(ws,f"{get_column_letter(i+1)}{hr}",h,HFONT,HFILL,CTR,BORD)
    ws.row_dimensions[hr].height=18
    for i,cls in enumerate(CLASSES):
        rr=hr+1+i; grp=[b for b in bunches if b["cls"]==cls]; cnt=len(grp)
        wt=sum(b["weight_kg"] for b in grp); v2=sum(b["price_rm"] for b in grp)
        pct=cnt/max(len(bunches),1); fill=PatternFill("solid",fgColor=C_HEX[cls])
        for j,(v,f) in enumerate(zip([cls,cnt,pct,wt,v2,BASIC_OER,OIL_PEN[cls],BASIC_OER-OIL_PEN[cls]*pct*100],
                                      ["@","0","0.0%","#,##0.0",'"RM"#,##0.00',"0.0","0.000","0.00"])):
            _wc(ws,f"{get_column_letter(j+1)}{rr}",v,BFONT,fill,CTR,BORD,f)
        ws.row_dimensions[rr].height=15
    tot=hr+1+len(CLASSES); tf=PatternFill("solid",fgColor="E8F5E9"); ff=Font(name="Arial",size=9,bold=True,color="1B5E20")
    for j,(v,f) in enumerate(zip(["TOTAL",len(bunches),1.0,tw,tr,BASIC_OER,"",""],["@","0","0%","#,##0.0",'"RM"#,##0.00',"0.0","",""])):
        _wc(ws,f"{get_column_letter(j+1)}{tot}",v,ff,tf,CTR,BORD,f)
    ws.row_dimensions[tot].height=16
    nr=tot+2; ws.merge_cells(f"A{nr}:H{nr}")
    _wc(ws,f"A{nr}","MPOB Limits: Ripe≥90% Underripe≤10% Unripe/Rotten/Empty=0% | Reject if Empty>20% or Dirty>30%",Font(name="Arial",size=8,italic=True,color="B71C1C"),PatternFill("solid",fgColor="FFF9C4"),LFT); ws.row_dimensions[nr].height=13
    ws.merge_cells(f"A{nr+1}:H{nr+1}"); _wc(ws,f"A{nr+1}","⚠ Prototype AI — verify with MPOB-licensed grading officer (Sec 3.2).",Font(name="Arial",size=8,italic=True,color="777777"),aln=LFT)

def _det(wb,bunches):
    ws=wb.create_sheet("Cell Detail"); ws.sheet_view.showGridLines=False
    ws.merge_cells("A1:P1"); _wc(ws,"A1","Cell-by-Cell Detail",TFONT,aln=CTR); ws.row_dimensions[1].height=22
    IW,IH=130,100
    hdrs=["#","Grid ID","Class","Conf%","MPOB Wt","Weight(kg)","Price(RM)","Basic OER%","Oil Pen%","Graded OER%","KER%","Radius","Date","Status","Photo"]
    for i,h in enumerate(hdrs): _wc(ws,f"{get_column_letter(i+1)}2",h,HFONT,HFILL,CTR,BORD)
    ws.row_dimensions[2].height=18; ws.freeze_panes="A3"
    today=datetime.now().strftime("%Y-%m-%d")
    for i,b in enumerate(bunches):
        rr=i+3; fill=PatternFill("solid",fgColor=C_HEX[b["cls"]])
        st2="✅ Good" if b["cls"]=="Ripe" else ("⚠️ Penalty" if b["cls"]=="Underripe" else "❌ Poor")
        vals=[i+1,b["gid"],b["cls"],b["conf"]*100,b["wt_class"],b["weight_kg"],b["price_rm"],BASIC_OER,b["oil_pen"],b["graded_oer"],b["graded_ker"],b["r"],today,st2,""]
        fmts=["0","@","@","0.0","@","#,##0.0",'"RM"#,##0.00',"0.0","0.0000","0.00","0.0","0","@","@","@"]
        for j,(v,f) in enumerate(zip(vals,fmts)): _wc(ws,f"{get_column_letter(j+1)}{rr}",v,BFONT,fill,CTR,BORD,f)
        if b["thumb"] is not None:
            xi=th2xl(b["thumb"]); xi.width=IW; xi.height=IH; ws.add_image(xi,f"{get_column_letter(len(hdrs))}{rr}")
        ws.row_dimensions[rr].height=IH*0.75
    for i,w in enumerate([4,8,12,12,14,14,14,10,11,11,10,10,12,10,17]):
        ws.column_dimensions[get_column_letter(i+1)].width=w

def _grid(wb,bunches,gc,gr):
    ws=wb.create_sheet("Grid Map"); ws.sheet_view.showGridLines=False
    ws.merge_cells("A1:Z1"); _wc(ws,"A1","Grid Map — Ramp Floor Layout",TFONT,aln=CTR); ws.row_dimensions[1].height=26
    IW,IH=130,100; CP,RP,SR,SC=2,9,3,2
    for c in range(gc):
        ec=get_column_letter(SC+c*CP); ec2=get_column_letter(SC+c*CP+1)
        ws.merge_cells(f"{ec}2:{ec2}2"); _wc(ws,f"{ec}2",f"Col {c+1}",HFONT,HFILL,CTR)
        ws.column_dimensions[ec].width=IW/7.5; ws.column_dimensions[ec2].width=IW/7.5
    ws.column_dimensions["A"].width=5
    gmap={b["gid"]:b for b in bunches}
    for r in range(gr):
        base=SR+r*RP; ws.merge_cells(f"A{base}:A{base+RP-1}")
        _wc(ws,f"A{base}",f"Row {r+1}",HFONT,HFILL,Alignment(horizontal="center",vertical="center",text_rotation=90))
        for sub in range(RP): ws.row_dimensions[base+sub].height=IH/RP*1.1
        for c in range(gc):
            g=f"R{r+1}C{c+1}"; b=gmap.get(g); ec=get_column_letter(SC+c*CP); ec2=get_column_letter(SC+c*CP+1)
            fill=PatternFill("solid",fgColor=C_HEX.get(b["cls"],"F5F5F5") if b else "F5F5F5")
            if not b:
                ws.merge_cells(f"{ec}{base}:{ec2}{base+RP-1}"); cc=ws[f"{ec}{base}"]
                cc.fill=fill; cc.border=BORD; cc.value=g; cc.font=Font(name="Arial",size=7,color="BBBBBB"); cc.alignment=CTR
                continue
            for sub in range(RP-2):
                for co in range(CP):
                    cell=ws.cell(row=base+sub,column=SC+c*CP+co); cell.fill=fill; cell.border=BORD
            if b["thumb"] is not None:
                xi=th2xl(b["thumb"]); xi.width=IW; xi.height=IH-24; ws.add_image(xi,f"{ec}{base}")
            cap_row=base+RP-2; cap_cell=ws.cell(row=cap_row,column=SC+c*CP)
            cap_cell.value=f"{g}  {b['cls']}\n{b['weight_kg']:.1f}kg|RM{b['price_rm']:.2f}\nConf:{b['conf']*100:.0f}%"
            cap_cell.font=Font(name="Arial",size=7,bold=True)
            cap_cell.alignment=Alignment(horizontal="center",vertical="center",wrap_text=True)
            cap_cell.fill=fill; cap_cell.border=BORD; ws.merge_cells(f"{ec}{cap_row}:{ec2}{cap_row+1}")

# ── Streamlit UI ───────────────────────────────────────────────
def main():
    st.set_page_config(page_title="FFB CCTV Scanner",page_icon="🌴",layout="wide")
    st.markdown("<div style='background:linear-gradient(110deg,#1b5e20,#2e7d32);padding:1.1rem 1.5rem;border-radius:8px;margin-bottom:1rem;'><h1 style='color:white;margin:0;font-size:1.65rem;'>🌴 FFB CCTV Real-Time Scanner</h1><p style='color:#a5d6a7;margin:0.25rem 0 0;font-size:0.85rem;font-family:monospace;'>MPOB Oil Palm Fruit Grading Manual · 2nd Edition (2003)</p></div>",unsafe_allow_html=True)

    with st.sidebar:
        st.header("⚙️ Settings")
        sw   = st.slider("Scene width (m)",2.0,10.0,5.0,0.5)
        gc   = st.slider("Grid columns",4,12,8)
        gr   = st.slider("Grid rows",2,10,6)
        price= st.slider("Price (RM/tonne)",400,1400,850,50)
        sgrid= st.toggle("Show grid overlay",True)
        st.divider()
        st.subheader("Detection")
        md   = st.slider("Min bunch spacing (px)",20,80,38)
        p2   = st.slider("Sensitivity",10,40,22)
        mn   = st.slider("Min radius (px)",8,30,14)
        mx   = st.slider("Max radius (px)",40,120,75)
        st.divider()
        st.subheader("MPOB Limits")
        for cls,lim in [("Ripe","≥90%"),("Underripe","≤10%"),("Unripe","0%"),("Rotten","0%"),("Empty","0%")]:
            st.caption(f"{C_EM[cls]} **{cls}**: {lim}")

    t1,t2,t3=st.tabs(["📷 Scan","📋 MPOB Standards","ℹ️ About"])

    with t1:
        c1,c2=st.columns([1,1],gap="large")
        with c1:
            st.subheader("Input")
            mode=st.radio("Source",["Image","Video"],horizontal=True)
            raw=None; bunches=[]; best_ann=None; src_name="unknown"

            if mode=="Image":
                up=st.file_uploader("Upload CCTV frame",type=["jpg","jpeg","png","bmp","webp"])
                if up:
                    arr=np.frombuffer(up.read(),np.uint8); raw=cv2.imdecode(arr,cv2.IMREAD_COLOR)
                    src_name=up.name; st.image(bgr2pil(raw),use_container_width=True,caption=up.name)
            else:
                every=st.sidebar.slider("Sample every N frames",5,60,15)
                up=st.file_uploader("Upload CCTV video",type=["mp4","avi","mov","mkv"])
                if up:
                    src_name=up.name
                    with tempfile.NamedTemporaryFile(suffix=".mp4",delete=False) as tf:
                        tf.write(up.read()); tmp=tf.name
                    prog=st.progress(0.0,text="Scanning…")
                    bunches,best_ann=proc_video(tmp,sw,gc,gr,md,p2,mn,mx,every,price,
                                                cb=lambda p:prog.progress(min(p,1.0),text=f"Scanning…{p*100:.0f}%"))
                    prog.progress(1.0,text="✅ Done"); os.unlink(tmp)
                    if best_ann is not None:
                        st.image(bgr2pil(best_ann),use_container_width=True,caption=f"Best frame — {len(bunches)} bunches")

        with c2:
            st.subheader("Results")
            if raw is not None:
                with st.spinner("Detecting…"):
                    bunches=proc_frame(raw,sw,gc,gr,md,p2,mn,mx,price)
                best_ann=annotate(raw,bunches,gc,gr,sgrid)
                st.image(bgr2pil(best_ann),use_container_width=True,caption=f"{len(bunches)} bunches")

            if not bunches:
                st.info("👆 Upload an image or video to begin."); st.stop()

            tw=sum(b["weight_kg"] for b in bunches); tr=sum(b["price_rm"] for b in bunches)
            rp=sum(1 for b in bunches if b["cls"]=="Ripe")/max(len(bunches),1)*100
            m1,m2,m3,m4=st.columns(4)
            m1.metric("Bunches",len(bunches)); m2.metric("Weight(kg)",f"{tw:.1f}")
            m3.metric("Value(RM)",f"{tr:.2f}"); m4.metric("Ripe%",f"{rp:.1f}%",delta="✅ Good" if rp>=90 else "⚠️ Low")

            st.subheader("Class Breakdown")
            st.bar_chart({f"{C_EM[c]} {c}":sum(1 for b in bunches if b["cls"]==c) for c in CLASSES if any(b["cls"]==c for b in bunches)},height=180)

            st.subheader("Bunch Detail")
            st.dataframe([{"ID":b["id"],"Grid":b["gid"],"Class":f"{C_EM[b['cls']]} {b['cls']}","Conf%":f"{b['conf']*100:.0f}%","Wt(kg)":b["weight_kg"],"OER%":b["graded_oer"],"RM":b["price_rm"]} for b in bunches],use_container_width=True,height=260)

            ep=sum(1 for b in bunches if b["cls"]=="Empty")/max(len(bunches),1)*100
            if ep>20:  st.error(f"🚫 REJECT LOAD — Empty {ep:.1f}%>20% (MPOB Sec 5.2.2)")
            elif rp<90: st.warning(f"⚠️ Ripe {rp:.1f}% below MPOB target ≥90%")
            else:       st.success("✅ Meets MPOB quality standards")

            st.divider()
            ts=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            xls=build_excel(bunches,best_ann,{"ts":ts,"src":src_name,"gc":gc,"gr":gr,"price":price})
            st.download_button("⬇️  Download Excel Report (.xlsx)",data=xls,
                file_name=f"FFB_Scan_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
            st.caption("3 sheets: Summary · Cell Detail · Grid Map (with bunch photos)")

    with t2:
        st.subheader("Bunch Classifications (MPOB Sec 4.3)")
        for cls,desc in [("Ripe","Reddish orange. ≥10 fresh sockets. >50% fruits attached. No penalty."),
                         ("Underripe","Purplish red. Mesocarp yellowish. <10 fresh sockets. Table IV penalty."),
                         ("Unripe","Black/purplish black. No fresh sockets. Heavy penalty Table III."),
                         ("Rotten","Blackish, rotten, mouldy. Table VI penalty."),
                         ("Empty",">90% fruitlets detached. Reject load if >20% of consignment.")]:
            with st.expander(f"{C_EM[cls]}  **{cls}**"):
                st.markdown(desc); st.caption(f"Oil penalty: **{OIL_PEN[cls]*100:.1f}% per 1%**")
        st.divider(); st.subheader("Basic Extraction Rate (Table I)")
        st.table({"Palm Age":["<3yr","3-4yr","4-18yr ✓",">18yr"],"OER% Peninsular":["16-18","18-20","20-21","19-20"],"KER% Peninsular":["4.0","5.0","5.5","5.5"]})
        st.error("🚫 Reject if Empty >20% of consignment"); st.error("🚫 Reject if Dirty >30% of consignment")

    with t3:
        st.subheader("About")
        st.markdown("""Based on **MPOB Oil Palm Fruit Grading Manual, 2nd Edition (2003)**.

| Component | Detail |
|-----------|--------|
| Detection | Hough Circle Transform (OpenCV headless) |
| Classification | HSV colour heuristic |
| Weight | Diameter → MPOB Table II proxy |
| Export | Excel: Summary · Cell Detail · Grid Map |

Upload image or video from CCTV/drone. Adjust detection sliders to match your camera angle and bunch size.
All results must be verified by a qualified MPOB-licensed grading officer (Sec 3.2).""")

if __name__=="__main__":
    main()
