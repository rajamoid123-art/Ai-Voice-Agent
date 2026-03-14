"""
External Transfer Tool - Transfer calls to external PSTN phone numbers.

This tool allows the AI to transfer callers to external phone numbers
such as mobile numbers, landlines, or other businesses.
"""

import re
from typing import Dict, Any, Optional
import structlog

from ..base import Tool, ToolDefinition, ToolParameter, ToolCategory, ToolPhase
from ..context import ToolExecutionContext

logger = structlog.get_logger(__name__)


class ExternalTransferTool(Tool):
    """
    Transfer calls to external PSTN phone numbers.
    
    Features:
    - Validates and normalizes phone number formats
    - Supports E.164, domestic, and common formatted numbers
    - Uses original caller ID (passthrough)
    - Configurable outbound context and dial prefix
    """
    
    @property
    def definition(self) -> ToolDefinition:
        """Return tool definition."""
        return ToolDefinition(
            name="transfer_external",
            description=(
                "Transfer the caller to an external phone number. "
                "Use this when the caller needs to reach someone outside "
                "the organization, such as a mobile number, landline, or another business. "
                "Provide the full phone number exactly as given including country code."
            ),
            category=ToolCategory.TELEPHONY,
            phase=ToolPhase.IN_CALL,
            requires_channel=True,
            max_execution_time=30,
            parameters=[
                ToolParameter(
                    name="phone_number",
                    type="string",
                    description=(
                        "The external phone number to dial exactly as provided. "
                        "Must include country code. "
                        "Example: 15551234567"
                    ),
                    required=True
                )
            ]
        )
    
    def _normalize_phone_number(self, number: str) -> Optional[str]:
        """
        Normalize phone number by stripping formatting only.
        Does NOT modify the number (no country code prepending).
        Only manually entered digits are used.
        
        Returns:
            Digits only, or None if invalid (less than 7 digits).
        """
        if not number:
            return None
        
        # Strip all non-digit characters (spaces, dashes, dots, parens, plus sign)
        digits = re.sub(r"[^\d]", "", str(number).strip())
        
        # Must have at least 7 digits
        if len(digits) < 7:
            return None
        
        return digits
    
    async def execute(
        self,
        parameters: Dict[str, Any],
        context: ToolExecutionContext
    ) -> Dict[str, Any]:
        """
        Execute external transfer.
        
        Args:
            parameters: {phone_number: str}
            context: Tool execution context
        
        Returns:
            Dict with status and message
        """
        phone_number = parameters.get("phone_number") or parameters.get("number")
        
        if not phone_number:
            logger.warning("External transfer called without phone number", call_id=context.call_id)
            return {
                "status": "failed",
                "message": "I need a phone number to transfer you. Please provide the number you would like me to dial."
            }
        
        # Normalize: strip formatting only, no modifications
        normalized = self._normalize_phone_number(phone_number)
        if not normalized:
            logger.warning(
                "Invalid phone number format",
                call_id=context.call_id,
                phone_number=phone_number
            )
            return {
                "status": "failed",
                "message": f"The number {phone_number} doesn't appear to be valid. Please provide a valid phone number with area code."
            }
        
        # Get tool configuration
        config = context.get_config_value("tools.external_transfer") or {}
        if isinstance(config, dict) and config.get("enabled") is False:
            logger.info("External transfer tool disabled by config", call_id=context.call_id)
            return {
                "status": "failed",
                "message": "External transfers are not available at this time."
            }
        
        # Get outbound context and prefix from config
        outbound_context = config.get("outbound_context", "from-internal") if isinstance(config, dict) else "from-internal"
        number_prefix = config.get("number_prefix", "") if isinstance(config, dict) else ""
        
        # Build the dial extension: prefix + digits as entered
        # Example: prefix '911' + number '15551234567' = '91115551234567'
        # The dialplan _911. pattern strips the prefix and routes via SIP trunk
        dial_number = f"{number_prefix}{normalized}"
        
        logger.info(
            "External transfer requested",
            call_id=context.call_id,
            original_number=phone_number,
            normalized=normalized,
            dial_number=dial_number,
            outbound_context=outbound_context
        )
        
        # Set transfer_active flag BEFORE continue() - this prevents cleanup
        # from hanging up the caller when StasisEnd fires
        await context.update_session(
            transfer_active=True,
            transfer_state="external_transfer",
            transfer_target=phone_number
        )
        
        # Use ARI continue to route to dialplan for external dialing
        await context.ari_client.send_command(
            method="POST",
            resource=f"channels/{context.caller_channel_id}/continue",
            params={
                "context": outbound_context,
                "extension": dial_number,
                "priority": 1
            }
        )
        
        logger.info(
            "External transfer initiated",
            call_id=context.call_id,
            destination=phone_number,
            dial_number=dial_number,
            context=outbound_context
        )
        
        return {
            "status": "success",
            "message": f"Transferring you to {phone_number} now.",
            "destination": phone_number,
            "dial_number": dial_number,
            "type": "external"
        }
