"""
Privacy & Compliance Utilities
==============================

HIPAA/GDPR compliant data handling, encryption, and audit logging.
"""

import os
import json
import hashlib
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any
from dataclasses import dataclass, asdict
import secrets

try:
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    import base64
    CRYPTO_AVAILABLE = True
except ImportError:
    CRYPTO_AVAILABLE = False


@dataclass
class AuditEntry:
    """Audit log entry for HIPAA compliance."""
    timestamp: str
    event_type: str
    user_id: str
    resource_type: str
    resource_id: str
    action: str
    ip_address: Optional[str] = None
    user_agent: Optional[str] = None
    status: str = "success"
    details: Optional[Dict[str, Any]] = None


class AuditLogger:
    """
    HIPAA-compliant audit logging.
    
    Logs all access to protected health information (PHI)
    with tamper-evident timestamping.
    """
    
    def __init__(
        self,
        log_path: str = "logs/audit.jsonl",
        console_output: bool = False,
    ):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.console_output = console_output
        
        # Setup logger
        self.logger = logging.getLogger("audit")
        self.logger.setLevel(logging.INFO)
        
        # File handler (append-only)
        file_handler = logging.FileHandler(self.log_path, mode='a')
        file_handler.setFormatter(logging.Formatter('%(message)s'))
        self.logger.addHandler(file_handler)
        
        if console_output:
            console_handler = logging.StreamHandler()
            console_handler.setFormatter(logging.Formatter(
                '[AUDIT] %(message)s'
            ))
            self.logger.addHandler(console_handler)
    
    def log(
        self,
        event_type: str,
        user_id: str,
        resource_type: str,
        resource_id: str,
        action: str,
        ip_address: Optional[str] = None,
        user_agent: Optional[str] = None,
        status: str = "success",
        details: Optional[Dict] = None,
    ):
        """
        Log an audit event.
        
        Args:
            event_type: Type of event (e.g., "PHI_ACCESS", "PREDICTION", "EXPORT")
            user_id: ID of user performing action
            resource_type: Type of resource (e.g., "fundus_image", "patient_record")
            resource_id: ID of the resource
            action: Action performed (e.g., "READ", "PREDICT", "DELETE")
            ip_address: Client IP address
            user_agent: Client user agent
            status: "success" or "failure"
            details: Additional context
        """
        entry = AuditEntry(
            timestamp=datetime.utcnow().isoformat() + "Z",
            event_type=event_type,
            user_id=user_id,
            resource_type=resource_type,
            resource_id=resource_id,
            action=action,
            ip_address=ip_address,
            user_agent=user_agent,
            status=status,
            details=details,
        )
        
        # Compute integrity hash
        entry_dict = asdict(entry)
        entry_json = json.dumps(entry_dict, sort_keys=True)
        integrity_hash = hashlib.sha256(entry_json.encode()).hexdigest()[:16]
        entry_dict["integrity_hash"] = integrity_hash
        
        self.logger.info(json.dumps(entry_dict))
    
    def log_prediction(
        self,
        user_id: str,
        request_id: str,
        patient_id: Optional[str] = None,
        predictions: Optional[Dict] = None,
        ip_address: Optional[str] = None,
    ):
        """Convenience method for logging predictions."""
        self.log(
            event_type="PREDICTION",
            user_id=user_id,
            resource_type="fundus_image",
            resource_id=request_id,
            action="ANALYZE",
            ip_address=ip_address,
            details={
                "patient_id_hash": self._hash_pii(patient_id) if patient_id else None,
                "tasks": list(predictions.keys()) if predictions else None,
            }
        )
    
    def log_data_access(
        self,
        user_id: str,
        patient_id: str,
        access_type: str,
        ip_address: Optional[str] = None,
    ):
        """Log access to patient data."""
        self.log(
            event_type="PHI_ACCESS",
            user_id=user_id,
            resource_type="patient_record",
            resource_id=self._hash_pii(patient_id),
            action=access_type,
            ip_address=ip_address,
        )
    
    def log_data_deletion(
        self,
        user_id: str,
        patient_id: str,
        deletion_type: str,
        ip_address: Optional[str] = None,
    ):
        """Log data deletion (GDPR right to erasure)."""
        self.log(
            event_type="DATA_DELETION",
            user_id=user_id,
            resource_type="patient_record",
            resource_id=self._hash_pii(patient_id),
            action=deletion_type,
            ip_address=ip_address,
            details={"gdpr_article": "17"},
        )
    
    @staticmethod
    def _hash_pii(value: str) -> str:
        """One-way hash for PII in logs."""
        return hashlib.sha256(value.encode()).hexdigest()[:16]


class PrivacyManager:
    """
    HIPAA/GDPR compliant data privacy manager.
    
    Handles:
    - Data anonymization
    - Encryption at rest
    - Secure deletion
    - Consent management
    """
    
    def __init__(
        self,
        encryption_key: Optional[str] = None,
        salt: Optional[str] = None,
    ):
        """
        Initialize privacy manager.
        
        Args:
            encryption_key: Base64-encoded encryption key (or from env)
            salt: Salt for hashing (or from env)
        """
        if not CRYPTO_AVAILABLE:
            logging.warning(
                "cryptography package not installed. "
                "Encryption features disabled."
            )
        
        self.salt = salt or os.getenv("PRIVACY_SALT", secrets.token_hex(16))
        
        if encryption_key:
            self._init_encryption(encryption_key)
        elif os.getenv("ENCRYPTION_KEY"):
            self._init_encryption(os.getenv("ENCRYPTION_KEY"))
        else:
            self.fernet = None
    
    def _init_encryption(self, key: str):
        """Initialize Fernet encryption with the provided key."""
        if not CRYPTO_AVAILABLE:
            self.fernet = None
            return
        
        try:
            # If key is already valid Fernet key
            self.fernet = Fernet(key.encode() if isinstance(key, str) else key)
        except Exception:
            # Derive key from password
            kdf = PBKDF2HMAC(
                algorithm=hashes.SHA256(),
                length=32,
                salt=self.salt.encode(),
                iterations=480000,
            )
            key_bytes = base64.urlsafe_b64encode(
                kdf.derive(key.encode() if isinstance(key, str) else key)
            )
            self.fernet = Fernet(key_bytes)
    
    def anonymize_patient_id(self, patient_id: str) -> str:
        """
        Generate anonymous identifier for a patient.
        
        Uses salted hash to create consistent but non-reversible ID.
        """
        salted = f"{patient_id}{self.salt}"
        return hashlib.sha256(salted.encode()).hexdigest()[:16]
    
    def anonymize_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Remove or hash sensitive fields from metadata.
        
        Fields to anonymize:
        - patient_id, name, dob, address, phone, email, ssn
        """
        sensitive_fields = {
            "patient_id", "name", "first_name", "last_name",
            "dob", "date_of_birth", "address", "phone", 
            "email", "ssn", "mrn", "medical_record_number"
        }
        
        anonymized = {}
        for key, value in metadata.items():
            if key.lower() in sensitive_fields:
                if value:
                    anonymized[f"{key}_hash"] = self.anonymize_patient_id(str(value))
            else:
                anonymized[key] = value
        
        return anonymized
    
    def encrypt_data(self, data: bytes) -> bytes:
        """Encrypt data at rest."""
        if self.fernet is None:
            raise RuntimeError("Encryption not initialized")
        return self.fernet.encrypt(data)
    
    def decrypt_data(self, encrypted_data: bytes) -> bytes:
        """Decrypt data."""
        if self.fernet is None:
            raise RuntimeError("Encryption not initialized")
        return self.fernet.decrypt(encrypted_data)
    
    def encrypt_file(self, input_path: Path, output_path: Optional[Path] = None) -> Path:
        """Encrypt a file."""
        output_path = output_path or input_path.with_suffix(input_path.suffix + ".enc")
        
        with open(input_path, "rb") as f:
            data = f.read()
        
        encrypted = self.encrypt_data(data)
        
        with open(output_path, "wb") as f:
            f.write(encrypted)
        
        return output_path
    
    def decrypt_file(self, input_path: Path, output_path: Optional[Path] = None) -> Path:
        """Decrypt a file."""
        if output_path is None:
            if input_path.suffix == ".enc":
                output_path = input_path.with_suffix("")
            else:
                output_path = input_path.with_suffix(".dec")
        
        with open(input_path, "rb") as f:
            encrypted = f.read()
        
        decrypted = self.decrypt_data(encrypted)
        
        with open(output_path, "wb") as f:
            f.write(decrypted)
        
        return output_path
    
    def secure_delete(self, file_path: Path, passes: int = 3):
        """
        Securely delete a file by overwriting with random data.
        
        Args:
            file_path: Path to file
            passes: Number of overwrite passes
        """
        if not file_path.exists():
            return
        
        file_size = file_path.stat().st_size
        
        with open(file_path, "r+b") as f:
            for _ in range(passes):
                f.seek(0)
                f.write(secrets.token_bytes(file_size))
                f.flush()
                os.fsync(f.fileno())
        
        file_path.unlink()
    
    def handle_erasure_request(
        self,
        patient_id: str,
        data_paths: list,
        audit_logger: Optional[AuditLogger] = None,
    ) -> Dict[str, Any]:
        """
        Handle GDPR Article 17 right to erasure request.
        
        Args:
            patient_id: Patient requesting erasure
            data_paths: List of paths containing patient data
            audit_logger: Logger for audit trail
            
        Returns:
            Summary of deletion actions
        """
        results = {
            "patient_id_hash": self.anonymize_patient_id(patient_id),
            "files_deleted": 0,
            "files_failed": 0,
            "timestamp": datetime.utcnow().isoformat(),
        }
        
        for path in data_paths:
            path = Path(path)
            try:
                if path.exists():
                    self.secure_delete(path)
                    results["files_deleted"] += 1
            except Exception as e:
                results["files_failed"] += 1
                logging.error(f"Failed to delete {path}: {e}")
        
        if audit_logger:
            audit_logger.log_data_deletion(
                user_id="system",
                patient_id=patient_id,
                deletion_type="GDPR_ERASURE",
            )
        
        return results


class ConsentManager:
    """
    Manage patient consent for data processing.
    
    Tracks consent status for different processing purposes
    as required by GDPR.
    """
    
    CONSENT_PURPOSES = [
        "screening",          # Basic disease screening
        "research",           # Use in anonymized research
        "model_training",     # Use for AI model improvement
        "data_sharing",       # Share with other healthcare providers
    ]
    
    def __init__(self, storage_path: str = "data/consent"):
        self.storage_path = Path(storage_path)
        self.storage_path.mkdir(parents=True, exist_ok=True)
    
    def record_consent(
        self,
        patient_id: str,
        purpose: str,
        granted: bool,
        timestamp: Optional[datetime] = None,
    ):
        """Record consent decision for a patient."""
        if purpose not in self.CONSENT_PURPOSES:
            raise ValueError(f"Invalid purpose: {purpose}")
        
        consent_file = self.storage_path / f"{self._hash_id(patient_id)}.json"
        
        # Load existing consents
        if consent_file.exists():
            with open(consent_file) as f:
                consents = json.load(f)
        else:
            consents = {"consents": [], "created": datetime.utcnow().isoformat()}
        
        # Add new consent record
        consents["consents"].append({
            "purpose": purpose,
            "granted": granted,
            "timestamp": (timestamp or datetime.utcnow()).isoformat(),
        })
        
        with open(consent_file, "w") as f:
            json.dump(consents, f, indent=2)
    
    def check_consent(self, patient_id: str, purpose: str) -> bool:
        """Check if patient has consented to a purpose."""
        consent_file = self.storage_path / f"{self._hash_id(patient_id)}.json"
        
        if not consent_file.exists():
            return False
        
        with open(consent_file) as f:
            consents = json.load(f)
        
        # Get most recent consent for this purpose
        relevant = [c for c in consents["consents"] if c["purpose"] == purpose]
        
        if not relevant:
            return False
        
        # Return most recent decision
        return relevant[-1]["granted"]
    
    @staticmethod
    def _hash_id(patient_id: str) -> str:
        return hashlib.sha256(patient_id.encode()).hexdigest()[:16]
