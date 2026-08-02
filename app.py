import streamlit as st
import whisper
import os
import json
import streamlit.components.v1 as components

# Page Configuration
st.set_page_config(page_title="Auto QA", layout="wide", page_icon="🎙️")

# Hide Streamlit default headers & menus for clean look
st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}
    .block-container {padding-top: 1rem; padding-bottom: 1rem;}
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_whisper_model():
    return whisper.load_model("tiny")

stt_model = load_whisper_model()

# Sidebar Audio Upload
st.sidebar.title("🎙️ Audio Input")
uploaded_file = st.sidebar.file_uploader("Upload Call Recording (.mp3, .wav, .m4a)", type=["mp3", "wav", "m4a"])

if uploaded_file is not None:
    if uploaded_file.size < 1024:
        st.error("⚠️ The uploaded audio file appears to be empty or corrupted.")
    else:
        temp_path = f"temp_{uploaded_file.name}"
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        try:
            with st.spinner("Transcribing call audio & evaluating quality parameters..."):
                result = stt_model.transcribe(temp_path, fp16=False)
                transcribed_text = result["text"]
        except Exception as e:
            st.error(f"⚠️ Error processing audio file: {e}")
            transcribed_text = ""
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)

        transcript_json = json.dumps(transcribed_text)
        file_name_clean = uploaded_file.name

        # Render Dashboard
        html_code = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
          <meta charset="UTF-8">
          <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
          <style>
            :root {{
              --bg-dark: #090d16;
              --card-bg: #111827;
              --card-border: #1f2937;
              --text-main: #f9fafb;
              --text-muted: #9ca3af;
              --primary: #3b82f6;
              --primary-accent: #60a5fa;
              --success: #10b981;
              --danger: #ef4444;
              --warning: #f59e0b;
            }}
            * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: 'Inter', system-ui, sans-serif; }}
            body {{ background-color: var(--bg-dark); color: var(--text-main); padding: 10px; }}
            .app-header {{ display: flex; justify-content: space-between; align-items: center; background: #111827; padding: 16px 20px; border-radius: 12px; border: 1px solid var(--card-border); margin-bottom: 16px; }}
            .dashboard-grid {{ display: grid; grid-template-columns: 1fr 1.8fr; gap: 16px; }}
            .panel {{ background: var(--card-bg); border-radius: 12px; border: 1px solid var(--card-border); padding: 16px; }}
            .stats-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 16px; }}
            .metric-card {{ background: #0b0f19; border-radius: 8px; padding: 12px; border: 1px solid var(--card-border); text-align: center; }}
            .metric-val {{ font-size: 1.4rem; font-weight: 700; margin-top: 4px; }}
            .metric-lbl {{ font-size: 0.7rem; font-weight: 600; color: var(--text-muted); text-transform: uppercase; }}
            textarea {{ width: 100%; height: 350px; background: #060911; border: 1px solid var(--card-border); border-radius: 8px; color: #e2e8f0; padding: 12px; font-size: 0.85rem; font-family: monospace; line-height: 1.5; resize: vertical; }}
            .table-container {{ max-height: 320px; overflow-y: auto; border: 1px solid var(--card-border); border-radius: 8px; background: #0b0f19; }}
            table {{ width: 100%; border-collapse: collapse; font-size: 0.8rem; text-align: left; }}
            th {{ background: #1f2937; color: var(--text-muted); padding: 10px; position: sticky; top: 0; }}
            td {{ padding: 10px; border-bottom: 1px solid var(--card-border); color: #d1d5db; }}
            .tag {{ padding: 2px 8px; border-radius: 10px; font-size: 0.68rem; font-weight: 600; }}
            .tag-Voice {{ background: rgba(16, 185, 129, 0.2); color: #34d399; }}
            .tag-Behavioural {{ background: rgba(59, 130, 246, 0.2); color: #93c5fd; }}
            .tag-Technical {{ background: rgba(245, 158, 11, 0.2); color: #fcd34d; }}
            .tag-Operational {{ background: rgba(139, 92, 246, 0.2); color: #c084fc; }}
            .status-pass {{ color: #34d399; font-weight: bold; }}
            .status-fail {{ color: #fca5a5; font-weight: bold; }}
            .badge-fatal {{ background: rgba(239, 68, 68, 0.2); color: #fca5a5; border: 1px solid #ef4444; padding: 1px 4px; border-radius: 4px; font-size: 0.6rem; }}
          </style>
        </head>
        <body>
          <div class="app-header">
            <div>
              <h2 style="font-size: 1.3rem; margin: 0;">🎙️ Auto QA</h2>
              <p style="font-size: 0.8rem; color: var(--text-muted); margin-top: 2px;">Audited against 30 parameters</p>
            </div>
            <div style="background: rgba(59,130,246,0.2); color: #60a5fa; padding: 4px 12px; border-radius: 12px; font-size: 0.8rem;">
              📁 {file_name_clean}
            </div>
          </div>

          <div class="dashboard-grid">
            <div class="panel">
              <h4 style="margin-bottom: 8px; color: #fff;">📝 Call Transcript</h4>
              <textarea id="transcriptText"></textarea>
            </div>

            <div class="panel">
              <div class="stats-row">
                <div class="metric-card">
                  <div class="metric-lbl">Total Score</div>
                  <div class="metric-val" id="scoreDisplay" style="color: #10b981;">0 / 100</div>
                </div>
                <div class="metric-card">
                  <div class="metric-lbl">Score %</div>
                  <div class="metric-val" id="pctDisplay">0%</div>
                </div>
                <div class="metric-card">
                  <div class="metric-lbl">Result</div>
                  <div class="metric-val" id="statusDisplay" style="font-size: 1.1rem;">-</div>
                </div>
                <div class="metric-card">
                  <div class="metric-lbl">Fatal Flags</div>
                  <div class="metric-val" id="fatalDisplay" style="color: #ef4444;">0</div>
                </div>
              </div>

              <div class="table-container">
                <table>
                  <thead>
                    <tr>
                      <th>#</th>
                      <th>Category</th>
                      <th>Parameter</th>
                      <th>Marks</th>
                      <th>Status</th>
                      <th>Remarks</th>
                    </tr>
                  </thead>
                  <tbody id="scorecardBody"></tbody>
                </table>
              </div>
            </div>
          </div>

          <script>
            const parameters = [
              {{ id: 1, category: "Voice", name: "Call Opening Script", max: 3, fatal: false, keywords: ["thank you for calling", "welcome", "my name is"] }},
              {{ id: 2, category: "Voice", name: "Authentication & Profiling", max: 5, fatal: true, keywords: ["verify", "confirm your account", "full name", "security question", "date of birth"] }},
              {{ id: 3, category: "Voice", name: "Active Listening & Paraphrasing", max: 3, fatal: false, keywords: ["understand that", "reconfirm", "let me make sure"] }},
              {{ id: 4, category: "Voice", name: "Voice Clarity", max: 2, fatal: false, keywords: [] }},
              {{ id: 5, category: "Voice", name: "Tone & Professionalism", max: 3, fatal: false, negKeywords: ["calm down", "whatever", "listen to me"] }},
              {{ id: 6, category: "Voice", name: "Avoidance of Dead Air", max: 2, fatal: false, negKeywords: ["[silence]"] }},
              {{ id: 7, category: "Voice", name: "Closing Script", max: 2, fatal: false, keywords: ["anything else", "have a great day", "thank you for choosing"] }},
              {{ id: 8, category: "Behavioural", name: "Empathy Displayed", max: 3, fatal: false, keywords: ["apologize for the inconvenience", "understand your frustration", "sorry to hear"] }},
              {{ id: 9, category: "Behavioural", name: "Ownership Demonstrated", max: 3, fatal: false, keywords: ["i will personally", "taking care of this", "i will check"] }},
              {{ id: 10, category: "Behavioural", name: "Patience with Customer", max: 3, fatal: false, negKeywords: ["stop talking"] }},
              {{ id: 11, category: "Behavioural", name: "Respect & Courtesy", max: 5, fatal: true, negKeywords: ["shut up", "stupid", "not my fault", "whatever"] }},
              {{ id: 12, category: "Behavioural", name: "Understanding Customer Concern", max: 4, fatal: false, keywords: ["root cause", "slowness", "disconnection"] }},
              {{ id: 13, category: "Behavioural", name: "Reassurance Provided", max: 3, fatal: false, keywords: ["rest assured", "don't worry", "we will resolve this"] }},
              {{ id: 14, category: "Behavioural", name: "Commitment Management", max: 4, fatal: true, negKeywords: ["guarantee 100%", "fix it in 5 minutes"] }},
              {{ id: 15, category: "Technical", name: "Correct Issue Identification", max: 5, fatal: true, keywords: ["speed", "browsing", "disconnection", "fault"] }},
              {{ id: 16, category: "Technical", name: "Customer Environment Validation", max: 3, fatal: false, keywords: ["router", "wi-fi", "lan", "connected devices"] }},
              {{ id: 17, category: "Technical", name: "Device Isolation Performed", max: 3, fatal: false, keywords: ["other device", "laptop", "mobile phone"] }},
              {{ id: 18, category: "Technical", name: "Network Status Verification", max: 4, fatal: false, keywords: ["backend", "outage", "degradation"] }},
              {{ id: 19, category: "Technical", name: "Basic Troubleshooting Compliance", max: 5, fatal: false, keywords: ["reboot", "restart", "power cycle"] }},
              {{ id: 20, category: "Technical", name: "Diagnostic Tools Interpretation", max: 3, fatal: false, keywords: ["diagnostic tool", "internal system"] }},
              {{ id: 21, category: "Technical", name: "Root Cause Identification", max: 4, fatal: false, keywords: ["probable cause", "fiber cable"] }},
              {{ id: 22, category: "Technical", name: "Correct Resolution Path Selected", max: 3, fatal: false, keywords: ["dispatch technician", "escalate", "resolved"] }},
              {{ id: 23, category: "Operational", name: "Ticket Creation & Classification", max: 4, fatal: false, keywords: ["ticket created", "reference number"] }},
              {{ id: 24, category: "Operational", name: "Routing & Escalation Accuracy", max: 4, fatal: false, keywords: ["assigned to tier 2", "field team"] }},
              {{ id: 25, category: "Operational", name: "Accurate Information & SLA Shared", max: 5, fatal: true, keywords: ["24 hours", "48 hours", "tat", "sla"] }},
              {{ id: 26, category: "Operational", name: "Documentation & Ticket Hygiene", max: 3, fatal: false, keywords: ["notes updated", "remarks entered"] }},
              {{ id: 27, category: "Operational", name: "Correct Resolution Category Selected", max: 3, fatal: false, keywords: ["resolved category"] }},
              {{ id: 28, category: "Operational", name: "Ticket Closed With User Confirmation", max: 4, fatal: true, keywords: ["may i close this ticket", "confirm if we can close"] }},
              {{ id: 29, category: "Operational", name: "Feedback Survey Message Informed", max: 1, fatal: false, keywords: ["survey", "feedback link"] }},
              {{ id: 30, category: "Operational", name: "QCM / Screenshot Attachment as per SOP", max: 1, fatal: false, keywords: ["screenshot attached", "qcm uploaded"] }}
            ];

            document.getElementById("transcriptText").value = {transcript_json};

            function runAudit() {{
              const text = document.getElementById("transcriptText").value.toLowerCase();
              let totalObtained = 0;
              let fatalCount = 0;
              const tbody = document.getElementById("scorecardBody");
              tbody.innerHTML = "";

              parameters.forEach(p => {{
                let scored = 0;
                let remark = "Missing in call audio";

                if (p.negKeywords && p.negKeywords.length > 0) {{
                  const matchedNeg = p.negKeywords.find(k => text.includes(k));
                  if (matchedNeg) {{
                    scored = 0;
                    remark = `Violation: "${{matchedNeg}}"`;
                    if (p.fatal) fatalCount++;
                  }} else {{
                    scored = p.max;
                    remark = "Compliant";
                  }}
                }} else if (p.keywords && p.keywords.length > 0) {{
                  const matchedPos = p.keywords.filter(k => text.includes(k));
                  if (matchedPos.length > 0) {{
                    scored = p.max;
                    remark = `Verified: "${{matchedPos[0]}}"`;
                  }} else {{
                    scored = 0;
                    if (p.fatal) fatalCount++;
                  }}
                }} else {{
                  scored = text.length > 50 ? p.max : 0;
                  remark = "Verified";
                }}

                totalObtained += scored;

                const row = document.createElement("tr");
                row.innerHTML = `
                  <td>${{p.id}}</td>
                  <td><span class="tag tag-${{p.category}}">${{p.category}}</span></td>
                  <td><strong>${{p.name}}</strong> ${{p.fatal ? '<span class="badge-fatal">FATAL</span>' : ''}}</td>
                  <td>${{scored}} / ${{p.max}}</td>
                  <td class="${{scored > 0 ? 'status-pass' : 'status-fail'}}">${{scored > 0 ? 'PASS' : 'FAIL'}}</td>
                  <td style="color: #9ca3af;">${{remark}}</td>
                `;
                tbody.appendChild(row);
              }});

              document.getElementById("scoreDisplay").innerText = `${{totalObtained}} / 100`;
              document.getElementById("pctDisplay").innerText = `${{totalObtained}}%`;
              document.getElementById("fatalDisplay").innerText = fatalCount;
              
              const statusElem = document.getElementById("statusDisplay");
              if (fatalCount > 0) {{
                statusElem.innerText = "FATAL FAIL";
                statusElem.style.color = "#ef4444";
              }} else if (totalObtained >= 85) {{
                statusElem.innerText = "PASSED";
                statusElem.style.color = "#10b981";
              }} else {{
                statusElem.innerText = "NEEDS COACHING";
                statusElem.style.color = "#f59e0b";
              }}
            }}

            runAudit();
          </script>
        </body>
        </html>
        """
        components.html(html_code, height=720, scrolling=True)

else:
    st.info("👈 Please upload a call recording file (.mp3 / .wav) in the sidebar to begin automatic analysis.")
