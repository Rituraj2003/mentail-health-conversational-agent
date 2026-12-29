document.getElementById("endChatBtn").addEventListener("click", async () => {
    try {
        const res = await fetch("http://127.0.0.1:5000/report");
        const data = await res.json();

        document.getElementById("reportSection").classList.remove("hidden");

        // Format nicely
        document.getElementById("reportContent").innerHTML = `
        <p><b>Total Messages:</b> ${data.total_messages}</p>
        <p><b>Dominant Emotion:</b> ${data.dominant_emotion}</p>
        <p><b>Start Emotion:</b> ${data.start_emotion}</p>
        <p><b>End Emotion:</b> ${data.end_emotion}</p>
        <p><b>Risk Level:</b> ${data.risk_flag ? "⚠️ High" : "Normal"}</p>
        <p><b>Insight:</b> ${data.insight}</p>
`;

    } catch (err) {
        console.error("Error fetching report:", err);
    }
});
function addMessage(sender, message) {
  const chatbox = document.getElementById("chatbox");

  const msgDiv = document.createElement("div");
  msgDiv.className = "mb-2";

  const label = document.createElement("strong");
  label.textContent = `${sender}: `;
  const textNode = document.createTextNode(message);

  msgDiv.appendChild(label);
  msgDiv.appendChild(textNode);

  chatbox.appendChild(msgDiv);

  chatbox.scrollTop = chatbox.scrollHeight;
}
async function sendMessage() {
  const input = document.getElementById("msg");
  const message = input.value;

  // show user message
  addMessage("You", message);

  const response = await fetch("http://127.0.0.1:5000/chat", {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ message: message }),
  });

  const data = await response.json();

  // show bot reply
  addMessage("Bot", data.reply);

  input.value = "";
}
