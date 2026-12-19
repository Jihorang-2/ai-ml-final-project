"""Windows: python run.py. Public replay: python run.py --replay."""
from pathlib import Path
import os,sys,zipfile,traceback,shutil,platform,importlib.util
top=Path(__file__).resolve().parent
sys.path.insert(0,str(top/"scripts"))
from common import *

def collect(checks):
    # Whitelist: never copy source files, screenshots, demo videos or the template into GitHub.
    out=ROOT/"deliver"; out.mkdir(exist_ok=True)
    sel=read(RESULT/"selection.json")
    test=read(RESULT/"test.json")
    details=[]
    for v in sel['models']:
        key=v['model']; t=test[key]
        details.append(f"| {key} | {v['epoch']} | {v['val_acc']:.2%} | {t['video_correct']}/{t['video_count']} | {t['video_acc']:.2%} | {t['win_acc']:.2%} |")
    readme=(ROOT/"README.md").read_text(encoding="utf-8")
    readme=readme.split("<!-- RESULTS -->")[0] + "<!-- RESULTS -->\n\n"
    readme+=f"선택한 모델은 {sel['chosen']}이다. 최고 검증 구간 정확도가 같을 때는 저장한 시점의 검증 손실이 더 낮은 모델을 골랐다. 테스트 영상은 선택 후에만 평가했다.\n\n"
    readme+="| 조건 | 선택 epoch | 검증 구간 정확도 | 테스트 정답 영상 수 | 영상 정확도 | 구간 정확도 |\n|---|---:|---:|---:|---:|---:|\n"
    readme+="\n".join(details)+"\n"
    plan=[ROOT/"run.py",ROOT/"requirements.txt",DATA/"clips.json",DATA/"labels.json",DATA/"split.json"]
    if (DATA/"takes.json").exists():plan.append(DATA/"takes.json")
    plan+=[ROOT/"scripts"/f for f in ["common.py","p1_create_raw_keypoints.py","p1_2_post_processing.py","p2_create_dataset.py","p3_train_mlp.py","p4_predict.py","demo.py","analysis.py"]]
    plan+=[DATA/r["file"] for r in read(DATA/"clips.json")]
    plan+=[WEIGHTS/(k+".pth") for k in VERSIONS]
    result_files=[RESULT/f for f in ["selection.json","training.csv","comparison.csv","training.png","test.json",
                    "predictions.json","video_predictions.csv","window_predictions.csv",
                    "confusion_matrix.png","quality.csv","split.csv","environment.json","details.csv","diagnostics.json"]]
    plan+=result_files
    if any(p.stat().st_size>25*1024**2 for p in plan):
        print("GitHub 웹 업로드 한도 25MB를 넘는 파일이 있어 별도 확인이 필요합니다.")
    with zipfile.ZipFile(out/"GitHub_only.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in plan:z.write(p,p.relative_to(ROOT).as_posix())
        z.writestr("README.md",readme)
        z.writestr(".gitignore","*.mp4\n*.MP4\n*.mov\n*.MOV\n*.avi\n*.AVI\n*.mkv\n*.MKV\n*.m4v\n*.M4V\n*.zip\nprivate/\nwork/\ndeliver/\n__pycache__/\n.vscode/\ndata/raw_videos/\ndata/test_videos/\n")
    with zipfile.ZipFile(out/"review.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
        for p in result_files:z.write(p,p.name)
        z.write(PRIVATE/"demo_info.json","demo_info.json")
        for q in checks["captures"]:z.write(PRIVATE/q["file"],q["file"])
        if (ROOT/"notes.txt").exists():z.write(ROOT/"notes.txt","notes.txt")
    shutil.copyfile(PRIVATE/"demo.mp4",out/"demo.mp4")
    print("\nGitHub_only.zip / review.zip / demo.mp4 저장 완료")
    print("제출 전 영상과 PDF를 확인하세요. review.zip에는 개인 테스트 화면 캡처가 들어 있습니다.")
    if not checks["length_ok"] or not checks["has_failure"]:
        print("주의: 아직 데모 제출 조건 미충족. 아래 항목을 확인하세요.")
        if not checks["length_ok"]:print("  - 테스트 영상 길이 합계가 실제로 60초 이상 필요합니다.")
        if not checks["has_failure"]:print("  - 오답 장면 없음. 추가 테스트 촬영을 하세요.")
    if (ROOT/"make_report.py").exists():
        import make_report
        make_report.build()

def main():
    if "--report" in sys.argv:
        collect(read(PRIVATE/"demo_info.json"))
        return
    import p1_create_raw_keypoints as p1
    if "--check" in sys.argv:
        videos=sources()
        check_counts([(g,c) for g,c,_ in videos])
        print("영상 개수 확인 완료. 복제 파일 여부와 검출 여부는 본 실행에서 확인합니다.")
        return
    if "--replay" not in sys.argv:
        p1.main()
    import p1_2_post_processing as post, p2_create_dataset as ds
    import p3_train_mlp as train, p4_predict as evaluate
    post.main(); ds.main()
    if "--predict" not in sys.argv:train.main()
    evaluate.main()
    import analysis
    analysis.main()
    if "--replay" in sys.argv:
        print("저장소의 키포인트로 재실행을 마쳤습니다. results/ 폴더를 확인하세요.")
        return
    import demo,torch,cv2,mediapipe as mp,matplotlib,imageio_ffmpeg
    save(RESULT/"environment.json",{"python":platform.python_version(),"torch":torch.__version__,
            "numpy":np.__version__,"opencv":cv2.__version__,"mediapipe":mp.__version__,
            "matplotlib":matplotlib.__version__,"imageio-ffmpeg":imageio_ffmpeg.__version__})
    info=demo.main()
    collect(info)
if __name__=="__main__":
    try:main()
    except Exception as e:
        msg=traceback.format_exc()
        (PRIVATE/"error.txt").write_text(msg,encoding="utf-8")
        print("\n중단:",e,"\n에러 내용은 private/error.txt 파일에 저장했습니다.")
        raise SystemExit(1)
