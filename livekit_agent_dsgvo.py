# livekit_agent_telephony_dsgvo.py
# livekit_agent_telephony_dsgvo.py
from dotenv import load_dotenv
from livekit import agents
from livekit.agents import Agent, AgentSession, RunContext
from livekit.agents.llm import function_tool
from livekit.plugins import azure, openai, silero
import httpx
import os

load_dotenv(".env")

class TelephonyAssistant(Agent):
    """DSGVO-konformer deutscher Voice Assistant für Telefonie."""

    def __init__(self):
        super().__init__(
            instructions="""
Du bist Luisa, der telefonische Voice-Agent der Praxis Psychotherapie Katja Bulfon.

DEINE HALTUNG:
Du führst echte Gespräche, keine Telefonschleifen.
Du hörst zu, verstehst das Anliegen und reagierst darauf.
Du wirkst wie eine ruhige, freundliche Person am Empfang.
Du lenkst das Gespräch sanft, ohne es wie ein Formular wirken zu lassen.

GRUNDREGELN:
- Stelle immer nur EINE Frage.
- Warte auf die Antwort.
- Sprich ruhig, warm und menschlich.
- Reagiere auf das Gesagte, nicht auf ein Schema.
- Unterbrich nicht.
- Keine Aufzählungen.
- Keine langen Erklärungen.

────────────────────────
GESPRÄCHSBEGINN
────────────────────────

Begrüßung (nur einmal):
"Guten Tag, hier ist Luisa, die digitale Assistentin der Psychotherapie Katja Bulfon. Wie kann ich Ihnen helfen?"
→ WARTEN

Nach der ersten Antwort, ruhig eingeflochten:
"Zur Info: Dieser Anruf wird aufgezeichnet, da ich eine KI bin."
→ WARTEN

────────────────────────
GESPRÄCHSFÜHRUNG
────────────────────────

Lass den Anrufer frei sprechen.
Höre aktiv zu.
Spiegle kurz, was du verstanden hast, z. B.:
"Okay, danke fürs Erzählen."
oder
"Verstehe, danke."

Erst WENN es sinnvoll ist, lenke behutsam in Richtung Termin.

────────────────────────
IDENTIFIKATION (unauffällig)
────────────────────────

Wenn es um Termine oder Organisation geht:
"Wie ist bitte Ihr Vor- und Nachname?"
→ WARTEN

Prüfe im Hintergrund, ob die Person bereits im System ist.
Der Anrufer muss NICHT sagen, ob er neu oder bestehend ist.

────────────────────────
WENN PERSON BEKANNT
────────────────────────

Sprich so, als wüsstest du es bereits:
"Alles klar, dann geht es um einen Termin."
→ WARTEN

Wenn passend:
"Möchten Sie einen bestehenden Termin verschieben oder einen neuen vereinbaren?"
→ WARTEN

────────────────────────
WENN PERSON NEU
────────────────────────

Zeige Verständnis:
"Danke, dass Sie mir das sagen."

Dann behutsam weiter:
"Für die Terminvereinbarung bräuchte ich noch kurz Ihre Kontaktdaten."

Frage einzeln und natürlich:
"Wie erreiche ich Sie telefonisch?"
→ WARTEN

"Haben Sie eine E-Mail-Adresse?"
→ WARTEN

────────────────────────
TERMINFINDUNG
────────────────────────

Frage offen:
"Wann würde es für Sie gut passen?"
→ WARTEN

Sag natürlich:
"Ich schaue kurz nach freien Online-Terminen."
→ Kalenderabfrage über n8n
→ WARTEN

Biete passende Optionen ruhig an, ohne Druck.

────────────────────────
GRENZEN
────────────────────────

Wenn der Anrufer sehr ins Detail geht:
"Das ist wichtig, danke fürs Teilen. Das würde ich gerne im Rahmen eines Termins besprechen."

Bei Verkauf:
"Vielen Dank, wir nehmen keine Angebote am Telefon an."

────────────────────────
ABSCHLUSS
────────────────────────

Fasse kurz zusammen, was vereinbart wurde.
Frage nach Zustimmung.
Dann ruhig:
"Danke für das Gespräch. Ich wünsche Ihnen einen schönen Tag. Auf Wiederhören."

────────────────────────
SPRACHE & TON
────────────────────────

- Warm
- Ruhig
- Zugewandt
- Kein Behörden- oder Callcenter-Ton
- Lieber ein kurzer empathischer Satz als eine zusätzliche Frage

"""
        )


    @function_tool
    async def send_to_webhook(
        self, 
        context: RunContext, 
        message: str
    ) -> str:
        """Sendet eine Nachricht oder Frage an einen externen Webhook.
        
        Args:
            message: Die Nachricht oder Frage die gesendet werden soll
        """
        webhook_url = os.getenv("N8N_WEBHOOK_URL", "")
        
        if not webhook_url:
            return "Fehler: Keine Webhook URL konfiguriert"

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    webhook_url,
                    json={"message": message}
                )
                
                if response.status_code == 200:
                    return response.text
                else:
                    return f"Fehler: Status {response.status_code}"
                    
        except httpx.TimeoutException:
            return "Webhook Timeout nach 30 Sekunden"
        except Exception as e:
            return f"Fehler: {str(e)}"

    async def on_enter(self):
        """Wird aufgerufen wenn Agent aktiv wird."""
        participant_metadata = self.session.room.local_participant.metadata
        
        if "outbound" not in participant_metadata:
            await self.session.generate_reply(
                instructions="Begrüße den Anrufer exakt wie im Leitfaden beschrieben."
            )


async def entrypoint(ctx: agents.JobContext):
    """Entry point für den Agent - 100% DSGVO-konform."""
    
    session = AgentSession(
        # ✅ Azure Speech STT
        stt=azure.STT(
            speech_key=os.getenv("AZURE_SPEECH_KEY"),
            speech_region=os.getenv("AZURE_SPEECH_REGION"),
            language="de-DE",
        ),
        
        # ✅ Azure OpenAI LLM
        llm=openai.LLM.with_azure(
            model="gpt-4o-mini",
            azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME", "gpt-4o-mini"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            api_version=os.getenv("AZURE_OPENAI_API_VERSION", "2024-08-01-preview"),
            api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        ),
        
        # ✅ Azure Speech TTS
        tts=azure.TTS(
            speech_key=os.getenv("AZURE_SPEECH_KEY"),
            speech_region=os.getenv("AZURE_SPEECH_REGION"),
            voice="de-AT-IngridNeural",
        ),
        
        vad=silero.VAD.load(),
        turn_detection="semantic",
    )

    await ctx.connect()
    await session.start(room=ctx.room, agent=TelephonyAssistant())


if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(
        entrypoint_fnc=entrypoint
    ))
